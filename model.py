"""
Mission 2 - 신고자(1) / 119대원(0) 분류 모델 (v2: 정확도 개선 버전)

입력  : 16kHz mono waveform 조각 (startAt~endAt 으로 자른 한 발화) + 발화 길이(초)
출력  : 2-class logit (0 = 119대원, 1 = 신고자)

v1 대비 개선점
  1) 채널(음색) 통계 브랜치 추가
     - v1 은 발화별 CMVN(평균/분산 정규화)으로 mel 대역별 평균을 지워버렸는데,
       이 평균 스펙트럼에 "전화선(신고자) vs 헤드셋(119대원)" 녹음 채널 차이가 가장 크게 담겨 있음
     - 정규화 전 log-mel 의 대역별 평균/표준편차(64+64)를 따로 MLP 로 받아 CNN 임베딩과 합침
  2) CNN 확장: 채널 수 (32,64,128,128) → (64,128,256,256)
  3) SpecAugment: 학습 시 주파수/시간 구간을 무작위로 가려 과적합 방지
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# Log-Mel spectrogram (torch 구현, torchaudio 불필요)
# ---------------------------------------------------------------------------
def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr, n_fft, n_mels, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    hz = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(0.0, np.minimum((bins - lo) / max(ce - lo, 1e-6),
                                           (hi - bins) / max(hi - ce, 1e-6)))
    return torch.from_numpy(fb)


class LogMel(nn.Module):
    def __init__(self, sr=SAMPLE_RATE, n_fft=512, win=400, hop=160, n_mels=64):
        super().__init__()
        self.n_fft, self.win, self.hop = n_fft, win, hop
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        self.register_buffer("fb", mel_filterbank(sr, n_fft, n_mels), persistent=False)

    def forward(self, wav):  # (B, T) -> (B, M, frames)
        spec = torch.stft(wav, self.n_fft, self.hop, self.win, self.window,
                          center=True, return_complex=True).abs().pow(2)
        return torch.log(torch.matmul(self.fb, spec) + 1e-6)


# ---------------------------------------------------------------------------
# CNN encoder
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, cin, cout, fstride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride=(fstride, 1), padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = None
        if cin != cout or fstride != 1:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=(fstride, 1), bias=False),
                                      nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.skip is None else self.skip(x)))


def spec_augment(x, mask, n_freq=2, max_f=8, n_time=2, max_t_ratio=0.1):
    """학습 시에만: mel 대역 일부와 시간 구간 일부를 0 으로 가림 (x: B,M,L)"""
    B, M, L = x.shape
    x = x.clone()
    lens = mask.sum(1)
    for b in range(B):
        for _ in range(n_freq):
            w = int(torch.randint(0, max_f + 1, (1,)))
            f0 = int(torch.randint(0, max(1, M - w), (1,)))
            x[b, f0:f0 + w] = 0
        Lb = int(lens[b])
        for _ in range(n_time):
            w = int(torch.randint(0, max(1, int(Lb * max_t_ratio)) + 1, (1,)))
            t0 = int(torch.randint(0, max(1, Lb - w), (1,)))
            x[b, :, t0:t0 + w] = 0
    return x


class SpeakerRoleNet(nn.Module):
    def __init__(self, n_mels=64, channels=(64, 128, 256, 256), emb_dim=192, dropout=0.3):
        super().__init__()
        self.logmel = LogMel(n_mels=n_mels)
        layers, cin, f = [], 1, n_mels
        for i, c in enumerate(channels):
            s = 1 if i == 0 else 2
            layers.append(ResBlock(cin, c, s))
            cin, f = c, math.ceil(f / s)
        self.encoder = nn.Sequential(*layers)
        feat = cin * f
        # attentive statistics pooling
        self.att = nn.Sequential(nn.Conv1d(feat, 128, 1), nn.Tanh(), nn.Conv1d(128, feat, 1))
        self.proj = nn.Sequential(nn.Linear(feat * 2, emb_dim), nn.BatchNorm1d(emb_dim), nn.ReLU())
        # 채널(음색) 통계 브랜치: 정규화 전 대역별 평균/표준편차
        self.stat = nn.Sequential(nn.BatchNorm1d(n_mels * 2), nn.Linear(n_mels * 2, 128),
                                  nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(emb_dim + 64 + 1, 128), nn.ReLU(),
                                  nn.Dropout(dropout / 2), nn.Linear(128, 2))

    def forward(self, wav, lengths, dur_sec):
        """
        wav      : (B, T) waveform (zero-padded)
        lengths  : (B,)  유효 샘플 수
        dur_sec  : (B,)  원래 발화 길이(endAt-startAt, 초)
        """
        x = self.logmel(wav)                                   # (B, M, L)
        n_frames = x.shape[-1]
        valid = (lengths // self.logmel.hop + 1).clamp(max=n_frames)
        mask = torch.arange(n_frames, device=x.device)[None] < valid[:, None]
        m = mask[:, None].float()

        # 대역별 평균/표준편차 (padding 제외) → 채널 통계 브랜치 입력
        mean = (x * m).sum(-1, keepdim=True) / m.sum(-1, keepdim=True)
        std = (((x - mean) ** 2) * m).sum(-1, keepdim=True).div(m.sum(-1, keepdim=True)).sqrt()
        s = self.stat(torch.cat([mean.squeeze(-1), std.squeeze(-1)], 1))

        # CNN 입력은 CMVN 정규화 (말소리 패턴에 집중)
        x = ((x - mean) / (std + 1e-5)) * m
        if self.training:
            x = spec_augment(x, mask)

        h = self.encoder(x.unsqueeze(1)).flatten(1, 2)         # (B, C*F', L)
        a = self.att(h).masked_fill(~mask[:, None], -1e4)
        w = torch.softmax(a, dim=-1)
        mu = (h * w).sum(-1)
        sg = ((h ** 2) * w).sum(-1).sub(mu ** 2).clamp(min=1e-6).sqrt()
        emb = self.proj(torch.cat([mu, sg], 1))

        d = torch.log1p(dur_sec)[:, None]
        return self.head(torch.cat([emb, s, d], 1))


def build_model(cfg=None):
    return SpeakerRoleNet(**(cfg or {}))
