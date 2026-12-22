import argparse
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

SOURCE = Path(__file__).resolve().parent / 'model/humanoid.xml'
DOWN = np.array([0., 0., -1.])


def model():
    root = ET.parse(SOURCE).getroot()
    for tag in ('contact', 'tendon', 'actuator', 'keyframe'):
        root.remove(root.find(tag))
    world = root.find('worldbody')
    for body in world.iter('body'):
        for j in body.findall('joint') + body.findall('freejoint'):
            body.remove(j)
    torso = world.find('body')
    waist = torso.find("body[@name='waist_lower']")
    pelvis = waist.find('body')
    waist.remove(pelvis)
    pelvis.attrib.update(pos='-.01 0 .857', childclass='body')
    world.append(pelvis)

    def ball(body, pos='0 0 0'):
        ET.SubElement(body, 'joint', name=body.get('name'), type='ball',
                      limited='false', pos=pos)

    ball(torso, '0 0 -.425')
    head = torso.find("body[@name='head']")
    ball(head, '0 0 -.06')
    for side, y in [('left', .034), ('right', -.034)]:
        eye = ET.SubElement(head, 'body', pos=f'.081 {y} .014')
        ET.SubElement(eye, 'joint', name='blink_'+side, type='slide',
                      axis='-1 0 0', range='0 .021')
        ET.SubElement(eye, 'geom', type='sphere', size='.014', rgba='.05 .12 .18 1')
        ET.SubElement(head, 'geom', fromto=f'.083 {y-.013} .014 .083 {y+.013} .014',
                      size='.003', rgba='.05 .12 .18 1')
    ET.SubElement(head, 'geom', type='sphere', size='.019', pos='.09 0 -.014',
                  rgba='.1 .8 .8 1')
    for side in ('left', 'right'):
        parent = torso
        for part, length in [('upper_arm_', .31), ('lower_arm_', .29)]:
            body = parent.find(f"body[@name='{part}{side}']")
            ball(body)
            body.find('geom').set('fromto', f'0 0 0 0 0 -{length}')
            body.find('body').set('pos', f'0 0 -{length}')
            parent = body
        palm = parent.find('body')
        ball(palm)
        sign = 1 if side == 'left' else -1
        palm.find('geom').attrib.update(type='box', size='.016 .042 .041',
                                        pos='0 0 -.041', zaxis='0 0 1')
        for i, lengths in enumerate(((.037,.032,.026), (.043,.026,.021),
                                     (.047,.03,.022), (.043,.028,.02), (.034,.021,.018))):
            base = palm
            pos = f'0 {sign*.037} -.025' if not i else f'0 {sign*(.05-.02*i)} -.081'
            for k, length in enumerate(lengths):
                base = ET.SubElement(base, 'body', name=f'digit_{side}_{i}_{k}', pos=pos)
                ball(base)
                pos = f'0 0 -{length}'
                ET.SubElement(base, 'geom', type='capsule', size='.009',
                              fromto='0 0 0 '+pos, rgba='.15 .8 .78 1' if k==2 else '.92 .76 .52 1')
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-6:
        raise ValueError('degenerate landmarks')
    return v / n


def frame(left, up):
    x = unit(np.cross(left, up))
    y = unit(left)
    return np.column_stack((x, y, np.cross(x, y)))


def along(v):
    z = -unit(v)
    ref = np.eye(3)[np.argmin(abs(z))]
    y = unit(np.cross(z, ref))
    return np.column_stack((np.cross(y, z), y, z))


def xyz(p, aspect=1):
    return np.array([-p.z, p.x, -p.y * aspect])


def track(result, aspect):
    out = {}
    pose = result.pose_world_landmarks
    if pose:
        pts = pose.landmark
        p = np.array([xyz(a) for a in pts])
        good = lambda *ids: all(pts[i].visibility > .55 for i in ids)
        if good(11, 12):
            up = p[11]+p[12]-p[23]-p[24] if good(23, 24) else -DOWN
            out['torso'] = frame(p[11]-p[12], up)
        for side, i in [('left', 11), ('right', 12)]:
            for part, k in [('upper_arm_', i), ('lower_arm_', i+2)]:
                if good(k, k+2):
                    out[part+side] = along(p[k+2]-p[k])
    if result.face_landmarks:
        f = lambda i: xyz(result.face_landmarks.landmark[i], aspect)
        out['head'] = frame(f(263)-f(33), f(10)-f(152))
        for side, ids in [('right',(33,160,158,133,153,144)),
                          ('left',(362,385,387,263,373,380))]:
            a,b,c,d,e,g = [f(i)[1:] for i in ids]
            width = np.linalg.norm(a-d)
            if width > .008:
                ratio = (np.linalg.norm(b-g)+np.linalg.norm(c-e))/(2*width)
                out['blink_'+side] = .021*np.clip((.235-ratio)/.095, 0, 1)
    for side, sign in [('left',1), ('right',-1)]:
        hand = getattr(result, side+'_hand_landmarks', None)
        if hand:
            p = np.array([xyz(a, aspect) for a in hand.landmark])
            try:
                palm = frame(sign*(p[5]-p[17]), p[0]-p[9])
                fingers = {f'digit_{side}_{i}_{k}': along(p[j+1]-p[j])
                           for i in range(5) for k in range(3) for j in [1+4*i+k]}
            except ValueError:
                continue
            out['hand_'+side] = palm
            out.update(fingers)
    return out


def apply(m, d, targets, alpha):
    # Filter world-space segment directions before converting to local joints.
    world = {0: np.eye(3)}
    for j in range(m.njnt):
        name = m.joint(j).name
        b = m.jnt_bodyid[j]
        q = d.joint(name).qpos
        if name.startswith('blink_'):
            q[0] += .9*(targets.get(name, 0.)-q[0])
            continue
        if name.startswith(('hand_', 'digit_')) and name not in targets:
            # Keep local finger poses attached to a moving forearm during occlusion.
            continue
        parent = world[m.body_parentid[b]]
        old = d.xmat[b].reshape(3, 3)
        goal = targets.get(name, old)
        if 'arm' in name or name.startswith('digit_'):
            # Minimal twist keeps the orientation continuous when lifting an arm.
            z = unit((1-alpha)*old[:, 2] + alpha*goal[:, 2])
            y = np.cross(z, old[:, 0])
            goal = frame(y, z) if np.linalg.norm(y) > 1e-6 else along(-z)
        else:
            mix = old*(1-alpha) + goal*alpha
            goal = frame(mix[:, 1], mix[:, 2])
        world[b] = goal
        mj.mju_mat2Quat(q, (parent.T @ goal).ravel())
    mj.mj_forward(m, d)


def demo(t):
    s = np.sin(t)
    targets = {'torso': frame(np.array([.3*s, 1, .15*s]), -DOWN),
               'head': frame(np.array([.85*s, 1, 0]), np.array([.3*np.cos(t), 0, 1]))}
    for side, sign in [('left', 1), ('right', -1)]:
        a = 1.2 + sign*s
        for part, angle in [('upper_arm_', a), ('lower_arm_', a+.85)]:
            targets[part+side] = along(np.array([.2, sign*np.sin(angle), -np.cos(angle)]))
        targets['blink_'+side] = .021 if t%3 < .24 else 0.
        palm = frame(np.array([0., -sign*np.cos(angle), -np.sin(angle)]),
                     np.array([0., -sign*np.sin(angle), np.cos(angle)]))
        targets['hand_'+side] = palm
        for i in range(5):
            for k in range(3):
                curl = (.5+.5*np.sin(2*t))*(k+1)*.95
                spread = sign*(.95 if i==0 else .12*(2.5-i))
                targets[f'digit_{side}_{i}_{k}'] = along(palm @ np.array(
                    [np.sin(curl), spread, -np.cos(curl)]))
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--check', action='store_true', help='Test 60 frames and exit')
    parser.add_argument('--no-mirror', action='store_true')
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    m = model()
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    import mujoco.viewer as viewer
    from contextlib import ExitStack
    with ExitStack() as stack:
        if not args.demo:
            import cv2
            cap = cv2.VideoCapture(args.camera)
            stack.callback(cap.release)
            if not cap.isOpened():
                raise SystemExit('웹캠을 열 수 없습니다. 기존 카메라 창을 종료하고 연결과 권한을 확인하거나 --camera 1 또는 --demo 를 사용하세요.')
            import mediapipe as mp
            tracker = stack.enter_context(mp.solutions.holistic.Holistic(model_complexity=1, refine_face_landmarks=True))
            stack.callback(cv2.destroyAllWindows)
        v = stack.enter_context(viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False))
        v.cam.lookat[:] = [0, 0, 1.3]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.25, 180, -4
        count = peak = 0
        while v.is_running():
            if args.demo:
                targets = demo(time.monotonic()*1.6)
                time.sleep(.016)
            else:
                ok, img = cap.read()
                if not ok:
                    raise SystemExit('카메라 영상이 끊겼습니다.')
                h, w = img.shape[:2]
                img = cv2.resize(img, (640, round(640*h/w)))
                if not args.no_mirror:
                    img = cv2.flip(img, 1)
                result = tracker.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                try:
                    targets = track(result, h/w)
                except ValueError:
                    targets = {}
                mp.solutions.drawing_utils.draw_landmarks(
                    img, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
                for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
                    if hand:
                        mp.solutions.drawing_utils.draw_landmarks(
                            img, hand, mp.solutions.holistic.HAND_CONNECTIONS)
                states = ['-' if 'blink_'+side not in targets else
                          ('shut' if targets['blink_'+side]>.011 else 'open')
                          for side in ('right','left')]
                cv2.putText(img, 'Eyes: '+' / '.join(states), (10,54), 0,.6,(30,255,170),2)
                label = '  '.join(['Face' if 'head' in targets else '-', 'Body' if 'torso' in targets else '-',
                                   f"Arm segments {sum('arm' in k for k in targets)}/4"])
                cv2.putText(img, label+'    Q: Exit', (10, 28), 0, .65, (30, 255, 170), 2)
                cv2.imshow('Tracking', img)
                if cv2.waitKey(1) & 255 in (27, 113) or cv2.getWindowProperty('Tracking', cv2.WND_PROP_VISIBLE) < 1:
                    break
            with v.lock():
                apply(m, d, targets, .42)
            v.sync()
            if args.check:
                count += 1
                peak = max(peak, len(targets))
                if count == 60:
                    print("60 frames OK, peak tracked joints:", peak, "/", m.njnt)
                    break


if __name__ == '__main__':
    main()
