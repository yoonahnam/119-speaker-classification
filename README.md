# 119 신고 음성 화자 분류 (신고자 / 119대원)

> 2026 데이터+AI 크리에이터 캠프 대학부 예선 · 팀 DataBloom의 Mission 2 (담당: [@yoonahnam](https://github.com/yoonahnam))

119 신고 전화 음성의 한 발화 조각(`startAt`~`endAt`)이 **신고자(speaker=1)** 인지 **119대원(speaker=0)** 인지 분류합니다. 평가 지표는 Accuracy입니다.

## 결과

| 항목 | 값 |
|---|---|
| 내부 검증 Accuracy (서울 Training 중 통화 단위 5% hold-out, 43,924발화) | 0.9179 |
| 공식 Validation Accuracy (3,640통화 / 111,947발화) | **0.9142** |
| 학습 환경 / 학습 시간 | Colab Pro L4 / epoch당 약 2시간 40분, 6 epoch |

| epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| hold-out Accuracy | 0.8945 | 0.9023 | 0.9087 | 0.9127 | 0.9169 | 0.9179 |

> 참고: 음향 특징 157개 + MLP 베이스라인(CPU 학습)은 공식 Validation 0.8826

## 접근 방법

- **모델**: log-mel 스펙트로그램 기반 ResNet형 CNN (3.81M 파라미터, `model.py`)
  ```
  waveform(16kHz) → log-mel(64) → ResNet 블록 4개(64-128-256-256) → attentive statistics pooling ─┐
                   └ 정규화 전 mel 대역별 평균·표준편차 (녹음 채널/음색 통계) → MLP ──────────────────┼→ 분류기 → 2-class
                     발화 길이 log(1 + endAt − startAt) ───────────────────────────────────────────┘
  ```
  - CNN 입력은 발화별로 정규화해 말소리 패턴에 집중하고, 정규화로 지워지는 대역별 평균 스펙트럼(전화선 vs 헤드셋 녹음 차이)은 별도 브랜치로 사용
- **입력**: json의 `startAt`, `endAt`으로 자른 한 발화 음성(16kHz mono)과 그 길이만 사용
- **학습**: 4초 random crop, batch 64, AdamW + OneCycle(lr 2e-3), 6 epoch, label smoothing 0.05, seed 42
  - 증강: SpecAugment(주파수·시간 마스킹), 볼륨 ±6dB, 약한 가우시안 노이즈 (label과 무관하게 동일 적용)
- **추론**: 발화가 8초보다 길면 가운데 8초 사용
- **데이터**: 서울 Training 29,200통화 / 889,358발화(신고자 462,197 · 119대원 427,161)를 통화 단위 95:5로 분할. 공식 Validation은 학습·모델 선택에 사용하지 않음
  - 분할 폴더(001~010)에 같은 통화의 wav와 json이 나뉘어 있어, 전체 폴더를 한 번에 탐색해 파일명으로 짝을 맞춤

## 파일 구성

| 파일 | 설명 |
|---|---|
| `train.ipynb` | 학습 노트북 (학습 로그, Validation 평가 포함) |
| `inference.py` | 추론 스크립트 (결과 CSV 생성) |
| `model.py` | 모델 정의 (log-mel, CNN, 채널 통계 브랜치) |
| `data.py` | wav/json 인덱싱, 발화 조각 로딩, 증강 |
| `train.py` | 학습 코드 (epoch마다 best/last 체크포인트 저장, 이어하기 지원) |
| `requirements.txt` | 필요 패키지 |

## 데이터와 가중치

AI-Hub **위급상황 음성/음향 (고도화) - 119 지능형 신고접수 음성 인식 데이터**를 사용했습니다.
원본 음성·전사, 통화별 예측 결과, 학습된 가중치는 이 저장소에 포함하지 않습니다.
데이터는 AI-Hub에서 직접 신청해 받고, 가중치는 아래 학습 방법으로 만들 수 있습니다.

## 실행 방법

```bash
pip install -r requirements.txt

python inference.py \
  --audio_dir {wav folder} \
  --label_dir {json folder} \
  --ckpt_path ckpt/mission2_best.pt \
  --output ./outputs/mission2.csv
```

- 출력 CSV 형식: `audio file name, startAt, endAt, speaker` (발화당 1행, 값은 `1`=신고자 / `0`=119대원)
- `--audio_dir`, `--label_dir`는 하위 폴더까지 재귀적으로 탐색합니다.

## 학습 방법

`train.ipynb`를 Colab(GPU)에서 위에서 아래로 실행합니다. Drive의 데이터셋을 Colab 로컬 디스크로 복사한 뒤 학습합니다.
세션이 끊기면 같은 셀을 다시 실행해 마지막으로 완료된 epoch 다음부터 이어서 학습합니다(실제로 epoch 3 이후 1회 이어서 학습).

## 규정 준수

- 외부 데이터 미사용 (AI-Hub 위급상황 음성/음향 데이터만 사용), 상용 AI API 미사용
- Training은 **서울 데이터만** 사용 (json `audioPath`로 필터, 29,200통화 모두 서울)
- 공식 Validation은 학습·모델 선택에 사용하지 않음 (모델 선택은 Training hold-out으로만)
- 라벨링 데이터는 `startAt`, `endAt`만 입력으로 사용, `speaker`는 학습 정답으로만 사용
- `text`, 발화 순서(홀짝), 같은 통화의 다른 발화 정보는 사용하지 않음 — 발화마다 독립적으로 예측
- 샘플별 라벨에 따른 전처리 차이 없음, 평가 데이터 전용 전처리 없음

## 실행 환경

Python 3.13, PyTorch, numpy, scipy, soundfile (학습·추론: Colab Pro, NVIDIA L4)
