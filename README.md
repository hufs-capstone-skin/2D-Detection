# 2D-Detection

피부 상태 분석 AI — 얼굴 이미지에서 **여드름·모공·포르피린**을 탐지하고 좌표를 JSON으로 반환한다.

## 파이프라인

```
얼굴 사진
  ↓ MediaPipe FaceLandmarker (468 포인트)
  ↓ 부위별 영역 마스킹 (T존 / 양볼 / 이마 등)
  ↓ White light  → 여드름 탐지 (YOLO, Tinny-Robot/acne)
  ↓ Cross-polarized → 모공 탐지 (OpenCV)
  ↓ UV light     → 포르피린 탐지 (OpenCV)
  ↓ 좌표 JSON 출력 (center / bbox / region)
```

## 디렉터리

```
.
├── scripts/
│   ├── analyze_skin.py        # 메인 분석 파이프라인
│   └── face_landmarker.task   # MediaPipe 얼굴 랜드마크 모델
├── requirements.txt
└── README.md
```

> ⚠️ `Evelab data/`(원본 얼굴 사진)와 `scripts/results/`(결과 이미지)는 **개인정보**라 `.gitignore`로 제외됨. 로컬에서만 사용.

## 실행 방법

```bash
# Python 3.9+ 필수
pip install -r requirements.txt
cd scripts
python analyze_skin.py
```

- 첫 실행 시 HuggingFace에서 `Tinny-Robot/acne` 모델(`acne.pt`)을 자동 다운로드한다.
- `analyze_skin.py`의 `evelab_base` 경로를 본인 데이터 위치로 수정해서 사용.

## 출력 포맷 (`detections.json`)

```jsonc
// 여드름
{"class":"acne","confidence":0.34,"center_x":1447,"center_y":2061,"area_px":1764,"bbox":[1426,2040,1468,2082],"region":"nose"}
// 모공 / 포르피린
{"class":"pore","center_x":1335,"center_y":953,"radius":2.6,"area_px":21,"zone":"t_zone"}
```

---

## 모델 탐색 기록 (시행착오)

| 출처 | 시도 | 결과 |
|---|---|---|
| **AI Hub** (한국인 피부상태 데이터) | NIA 제공 PyTorch 모델 | ❌ 출력 라벨 체계 불일치 + 32GB 환경(EGGA/Docker) 부담으로 보류 |
| **HuggingFace** `Tinny-Robot/acne` | 여드름 zero-shot 추론 | ✅ 동작 (오탐지 일부 존재) → 현재 채택 |
| **Roboflow Universe** | 모공/피부 모델 적용 | ❌ 우리 데이터(다광원·근접 피부)에 맞는 모델 부재 / 성능 미달 |
| **YOLO-seg 자체 학습** | 모공·기미·여드름 직접 학습 | ❌ **데이터셋 부족**으로 정확도 미달 |

→ **결론: 데이터셋 확보가 최우선 과제.** 현재는 오픈모델(여드름) + OpenCV(모공/포르피린) 조합으로 동작.

---

## 환경 구축 시행착오 (Windows + 한글 경로)

| 문제 | 원인 | 해결 |
|---|---|---|
| `mediapipe` import 불가 (`TypeError: 'type' object is not subscriptable`) | mediapipe 0.10.x가 `list[]` 문법(PEP 585) 사용 → **Python 3.8 미지원** | **Python 3.9+** 사용 |
| `numpy.core.multiarray failed to import` | ultralytics가 numpy 2.x를 끌어와 matplotlib와 ABI 충돌 | `numpy<2.0` 고정 |
| MediaPipe `Unable to open file ... face_landmarker.task, errno=-1` | C++ 파일 리더가 **한글 경로** 처리 불가 | `model_asset_path` → `model_asset_buffer`로 파일을 바이트로 읽어 전달 |
| `pip` 권한 오류 (`WinError 5`) | `Program Files` 쓰기 권한 없음 | `pip install --user` |

### 핵심 코드 패치 (한글 경로 대응)

```python
# before
base_options=mp_python.BaseOptions(model_asset_path=str(_LANDMARKER_MODEL))
# after
base_options=mp_python.BaseOptions(model_asset_buffer=Path(_LANDMARKER_MODEL).read_bytes())
```
