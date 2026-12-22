from mirror import model, apply, demo, along, mj, np

m = model()
d = mj.MjData(m)
mj.mj_forward(m, d)
shoulder = d.body('upper_arm_left').xpos.copy()
for _ in range(30):
    apply(m, d, {part+'_arm_left': along(np.array([0,1.,0])) for part in ('upper','lower')}, .42)
np.testing.assert_allclose(d.body('hand_left').xpos, shoulder+[0,.6,0], atol=1e-5)
for t in np.linspace(0, 10, 500):
    apply(m, d, demo(t), .42)
    assert np.isfinite(d.qpos).all()
before = d.xpos.copy()
apply(m, d, {}, .42)
np.testing.assert_allclose(d.xpos, before, atol=1e-7)

from types import SimpleNamespace as Obj
from mirror import track

def point(x,y,z=0):
    return Obj(x=x,y=y,z=z)

face = [point(0,0) for _ in range(478)]
face[10], face[152] = point(.5,.2), point(.5,.8)
for ids,x,h in [((33,160,158,133,153,144),.3,0), ((362,385,387,263,373,380),.6,.015)]:
    for i,dx,dy in zip(ids,[0,.03,.07,.1,.07,.03],[0,-h,-h,0,h,h]):
        face[i] = point(x+dx,.4+dy)
hand = [point(.5,.7)] + [point(.4+.05*i,.6-.04*k) for i in range(5) for k in range(4)]
hand[8] = point(hand[7].x,hand[7].y,-.04)
result = Obj(pose_world_landmarks=None,face_landmarks=Obj(landmark=face),
             left_hand_landmarks=Obj(landmark=hand))
targets = track(result,1.)
assert targets['blink_right']==.021 and targets['blink_left']==0
assert sum(k.startswith('digit') for k in targets)==15
mj.mj_resetData(m,d)
mj.mj_forward(m,d)
for _ in range(25):
    apply(m,d,targets,.42)
assert d.joint('blink_right').qpos[0]>.02
assert d.joint('blink_left').qpos[0]==0
np.testing.assert_allclose(-d.body('digit_left_1_2').xmat.reshape(3,3)[:,2],[1,0,0],atol=.001)
print('PASS')
