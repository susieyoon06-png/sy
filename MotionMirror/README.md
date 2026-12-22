# MotionMirror

웹캠 앞에서 움직이면 MuJoCo 휴머노이드가 얼굴 방향, 눈 깜빡임, 상체와 양팔, 손목과 손가락 움직임을 따라 합니다. 하체는 고정되고 영상은 로컬에서 처리합니다.

## 실행

Ubuntu에서 Python 3.12, venv, 웹캠과 그래픽 화면을 사용했습니다. 처음 실행하면 인터넷으로 필요한 패키지를 내려받아 전용 가상환경에 설치합니다.

```bash
git clone https://github.com/susieyoon06-png/sy.git
cd sy/MotionMirror
./run.sh
```

얼굴과 양손, 허리가 화면에 들어오게 서세요. 카메라 창에서 Q 또는 Esc로 종료합니다. 카메라가 열리지 않으면 다른 앱에서 웹캠을 사용 중인지 확인하세요.

| 명령 | 기능 |
| --- | --- |
| `./run.sh --no-mirror` | 기본 좌우 반전 해제 |
| `./run.sh --camera 1` | 두 번째 카메라 선택 |
| `./run.sh --demo` | 웹캠 없이 예제 동작 재생 |
| `./run.sh --check` | 웹캠 60프레임 처리 후 종료 |
| `./run.sh --demo --check` | 데모 60프레임 처리 후 종료 |
| `env -u PYTHONPATH .venv/bin/python test_motion.py` | 설치 후 합성 좌표로 동작 검증 |

손이 작게 보이거나 가려지면 손가락 추적이 끊길 수 있습니다. 깊이는 단일 카메라로 추정합니다. 자세를 직접 지정하므로 균형이나 충돌을 고려한 물리 제어에는 사용할 수 없습니다.

[개발일지](DEVLOG.md) · [소스코드](mirror.py)

모델은 MuJoCo 4.1.0 배포본의 model/humanoid/humanoid.xml을 그대로 포함했습니다. 원본 저작권은 DeepMind Technologies Limited에 있으며 [Apache License 2.0](model/LICENSE)이 적용됩니다. 관절과 형상 변경은 실행 중 메모리에서 수행합니다.
