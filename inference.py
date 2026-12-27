"""
Mission 2 추론 코드 - 신고자(1) / 119대원(0) 분류

실행:
  python inference.py --audio_dir {wav folder} --label_dir {json folder} \
                      --ckpt_path {checkpoint file} --output ./outputs/mission2.csv

- label json 에서는 각 utterance 의 startAt, endAt 만 읽어 음성을 자름 (text/speaker 등 사용 안 함)
- 출력 CSV 컬럼: audio file name, startAt, endAt, speaker
"""
import argparse
import csv
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import SegmentDataset, build_index, collate  # noqa: E402
from model import build_model  # noqa: E402

MAX_SEC = 8.0  # 긴 발화는 가운데 8초만 사용 (학습 hold-out 평가와 동일한 전처리)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--label_dir", required=True)
    ap.add_argument("--ckpt_path", required=True)
    ap.add_argument("--output", default="./outputs/mission2.csv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt_path, map_location=device)
    model = build_model(ck.get("cfg")).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    items = build_index(a.audio_dir, a.label_dir, with_label=False)
    loader = DataLoader(SegmentDataset(items, MAX_SEC), a.batch_size, num_workers=a.workers,
                        collate_fn=collate)
    preds = [1] * len(items)
    with torch.no_grad():
        for wav, lens, dur, _, idx in loader:
            p = model(wav.to(device), lens.to(device), dur.to(device)).argmax(1).cpu().tolist()
            for i, v in zip(idx.tolist(), p):
                preds[i] = v

    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["audio file name", "startAt", "endAt", "speaker"])
        for it, p in zip(items, preds):
            w.writerow([os.path.basename(it["wav"]), it["start"], it["end"], p])
    print(f"saved {len(items)} rows -> {a.output}")


if __name__ == "__main__":
    main()
