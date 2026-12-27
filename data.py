"""
Mission 2 데이터 로딩 유틸

- label_dir 아래의 모든 .json 을 재귀적으로 찾고, 같은 파일명(stem)의 .wav 를 audio_dir 에서 찾음
- 각 utterance 의 startAt/endAt(ms) 로 음성을 잘라 한 샘플로 사용
- 입력으로 쓰는 annotation 은 startAt, endAt 뿐 (speaker 는 학습 시 정답으로만 사용)
- text, 발화 순서(index), gender 등 다른 annotation 은 전혀 사용하지 않음
"""
import json
import os
import random
from math import gcd

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from model import SAMPLE_RATE


def _walk(roots, ext):
    """roots(폴더 1개 또는 여러 개) 아래를 재귀 탐색해 {파일명 stem: 경로} 반환.
    분할 압축(001~010) 때문에 같은 통화의 wav 와 json 이 서로 다른 폴더에 있을 수 있어
    여러 폴더를 한꺼번에 탐색함."""
    if isinstance(roots, str):
        roots = [roots]
    out = {}
    for root in roots:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.lower().endswith(ext):
                    out.setdefault(os.path.splitext(fn)[0], os.path.join(dp, fn))
    return out


def read_json(path):
    for enc in ("utf-8", "utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc) as f:
                return json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return None


def build_index(audio_dir, label_dir, with_label=True, seoul_only=False):
    """
    반환: list of dict(wav, start, end, [label], call)
      seoul_only=True 이면 audioPath 에 'Seoul'/'서울' 이 들어간 통화만 사용
      (대회 규정: Training set 은 서울 데이터만 사용 — 학습 데이터 필터링 용도로만 사용)
    """
    wavs = _walk(audio_dir, ".wav")
    items, n_json, n_nowav, n_notseoul = [], 0, 0, 0
    for stem, jpath in sorted(_walk(label_dir, ".json").items()):
        d = read_json(jpath)
        if not isinstance(d, dict) or "utterances" not in d:
            continue
        n_json += 1
        if seoul_only:
            ap = str(d.get("audioPath", ""))
            if "seoul" not in ap.lower() and "서울" not in ap:
                n_notseoul += 1
                continue
        wav = wavs.get(stem)
        if wav is None:
            n_nowav += 1
            continue
        for u in d["utterances"]:
            try:
                s, e = int(u["startAt"]), int(u["endAt"])
            except (KeyError, TypeError, ValueError):
                continue
            it = {"wav": wav, "start": s, "end": e, "call": stem}
            if with_label:
                try:
                    it["label"] = int(u["speaker"])
                except (KeyError, TypeError, ValueError):
                    continue
                if it["label"] not in (0, 1) or e <= s:
                    continue
            items.append(it)
    print(f"[index] json={n_json}  no_wav={n_nowav}  not_seoul={n_notseoul}  utterances={len(items)}")
    return items


_info_cache = {}


def load_segment(path, start_ms, end_ms, max_sec=None, rand_crop=False):
    """wav 파일에서 [start_ms, end_ms] 구간만 읽어 16kHz mono float32 로 반환"""
    if path not in _info_cache:
        info = sf.info(path)
        _info_cache[path] = (info.samplerate, info.frames)
    sr, n = _info_cache[path]
    a = max(0, int(start_ms * sr / 1000))
    b = min(n, int(end_ms * sr / 1000))
    if max_sec is not None and (b - a) > max_sec * sr:
        L = int(max_sec * sr)
        off = random.randint(0, (b - a) - L) if rand_crop else ((b - a) - L) // 2
        a, b = a + off, a + off + L
    if b <= a:
        return np.zeros(int(0.1 * SAMPLE_RATE), np.float32)
    x, _ = sf.read(path, start=a, stop=b, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g).astype(np.float32)
    if len(x) < int(0.1 * SAMPLE_RATE):  # 너무 짧은 조각은 0.1초까지 zero-pad
        x = np.pad(x, (0, int(0.1 * SAMPLE_RATE) - len(x)))
    return x


class SegmentDataset(Dataset):
    def __init__(self, items, max_sec=4.0, train=False):
        self.items, self.max_sec, self.train = items, max_sec, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x = load_segment(it["wav"], it["start"], it["end"], self.max_sec, rand_crop=self.train)
        if self.train:  # 간단한 augmentation: 볼륨 변화 + 약한 가우시안 노이즈
            x = x * (10 ** (random.uniform(-6, 6) / 20))
            if random.random() < 0.3:
                x = x + np.random.randn(len(x)).astype(np.float32) * random.uniform(1e-4, 3e-3)
        dur = (it["end"] - it["start"]) / 1000.0
        return x, dur, it.get("label", -1), i


def collate(batch):
    xs, durs, ys, idx = zip(*batch)
    lens = torch.tensor([len(x) for x in xs])
    wav = torch.zeros(len(xs), int(lens.max()))
    for k, x in enumerate(xs):
        wav[k, : len(x)] = torch.from_numpy(x)
    return wav, lens, torch.tensor(durs, dtype=torch.float32), torch.tensor(ys), torch.tensor(idx)
