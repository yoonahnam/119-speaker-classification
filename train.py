"""
Mission 2 학습 스크립트  (노트북 train.ipynb 에서 import 해서 사용)

- 매 epoch 끝에 ckpt/..._last.pt 로 이어하기용 체크포인트 저장
  → Colab 세션이 끊겨도 같은 셀을 다시 실행하면 마지막 epoch 다음부터 이어서 학습

- Training 폴더들(서울 데이터)로만 학습
- 학습 데이터의 5% 를 통화(call) 단위로 떼어 내부 검증(hold-out)용으로 사용 → best 모델 선택
- Validation 폴더는 학습/모델 선택에 쓰지 않고, 마지막에 최종 성능 확인용으로만 평가
"""
import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import SegmentDataset, build_index, collate
from model import build_model


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def split_by_call(items, ratio=0.05, seed=0):
    calls = sorted({it["call"] for it in items})
    random.Random(seed).shuffle(calls)
    hold = set(calls[: max(1, int(len(calls) * ratio))])
    return [it for it in items if it["call"] not in hold], [it for it in items if it["call"] in hold]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for wav, lens, dur, y, _ in loader:
        p = model(wav.to(device), lens.to(device), dur.to(device)).argmax(1).cpu()
        correct += (p == y).sum().item(); total += len(y)
    return correct / max(total, 1)


def run(train_dirs, val_dir=None, out="ckpt/mission2_best.pt", epochs=8, batch_size=64,
        lr=2e-3, max_sec=4.0, workers=4, seoul_only=True, max_items=None, seed=42, device=None):
    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    # 모든 Training 폴더를 한꺼번에 인덱싱 (wav/json 이 서로 다른 분할 폴더에 있어도 짝을 찾도록)
    items = build_index(train_dirs, train_dirs, with_label=True, seoul_only=seoul_only)
    if max_items:
        random.Random(seed).shuffle(items); items = items[:max_items]
    tr, ho = split_by_call(items, 0.05, seed)
    n1 = sum(it["label"] for it in tr)
    print(f"train={len(tr)} (신고자 {n1} / 119대원 {len(tr)-n1})   holdout={len(ho)}")

    dl_tr = DataLoader(SegmentDataset(tr, max_sec, train=True), batch_size, shuffle=True,
                       num_workers=workers, collate_fn=collate, drop_last=True,
                       persistent_workers=workers > 0)
    dl_ho = DataLoader(SegmentDataset(ho, 8.0), batch_size, num_workers=workers, collate_fn=collate)

    cfg = {}
    model = build_model(cfg).to(device)
    print(f"params = {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(dl_tr), pct_start=0.1)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    best, start_ep = -1, 1
    last = out.replace(".pt", "_last.pt")
    if os.path.exists(last):  # 이어하기
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); best, start_ep = ck["best"], ck["epoch"] + 1
        sched.total_steps = epochs * len(dl_tr)  # epoch 수를 바꿔서 이어해도 오류 안 나게
        print(f"[resume] epoch {ck['epoch']} 까지 완료된 체크포인트에서 이어서 학습 (best={best:.4f})")
    for ep in range(start_ep, epochs + 1):
        model.train(); t0 = time.time(); tot = cor = 0; lsum = 0.0
        for step, (wav, lens, dur, y, _) in enumerate(dl_tr, 1):
            wav, lens, dur, y = wav.to(device), lens.to(device), dur.to(device), y.to(device)
            logit = model(wav, lens, dur)
            loss = F.cross_entropy(logit, y, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            lsum += loss.item() * len(y); tot += len(y); cor += (logit.argmax(1) == y).sum().item()
            if step % 1000 == 0:
                print(f"  ep{ep} step {step}/{len(dl_tr)} loss {lsum/tot:.4f} acc {cor/tot:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        acc_ho = evaluate(model, dl_ho, device)
        print(f"[epoch {ep}] train_loss {lsum/tot:.4f} train_acc {cor/tot:.4f} "
              f"holdout_acc {acc_ho:.4f}  time {time.time()-t0:.0f}s", flush=True)
        if acc_ho > best:
            best = acc_ho
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "epoch": ep,
                        "holdout_acc": acc_ho}, out)
            print(f"  -> best 저장: {out}")
        torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best}, last)

    print(f"best holdout acc = {best:.4f}")
    if val_dir:  # 최종 확인용 (학습/선택에는 사용하지 않음)
        ck = torch.load(out, map_location=device)
        model.load_state_dict(ck["state_dict"])
        va = build_index(val_dir, val_dir, with_label=True, seoul_only=False)
        dl_va = DataLoader(SegmentDataset(va, 8.0), batch_size, num_workers=workers, collate_fn=collate)
        print(f"[Validation] accuracy = {evaluate(model, dl_va, device):.4f}  (n={len(va)})")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dirs", nargs="+", required=True)
    ap.add_argument("--val_dir")
    ap.add_argument("--out", default="ckpt/mission2_best.pt")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_items", type=int)
    ap.add_argument("--no_seoul_filter", action="store_true")
    a = ap.parse_args()
    run(a.train_dirs, a.val_dir, a.out, a.epochs, a.batch_size, workers=a.workers,
        seoul_only=not a.no_seoul_filter, max_items=a.max_items)
