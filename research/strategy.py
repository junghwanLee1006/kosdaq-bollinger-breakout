"""진입 필터 정의(표본내 2011-2018에서 결정)."""
import _root
import os

import numpy as np
import pandas as pd

K = float(os.environ.get("BAND_K", 1.39))   # 상단 밴드 배수. 예: BAND_K=0.84 python research/market_split.py
# 아래 밴드폭 기준은 K와 무관하게 σ/MA250 < 0.15로 고정된다(1.39σ 밴드로 환산한 값)
MAX_BANDWIDTH = 2 * 1.39 * 0.15     # (상단-하단)/중심선 < 41.7%  <=> σ/MA250 < 0.15
MAX_DAY_RET = 0.07                  # 돌파 당일 상승률 7% 미만
MAX_TURNOVER = 0.01                 # 20일 평균 거래대금 / 시가총액 < 1%


def parts(D, bw=MAX_BANDWIDTH, day=MAX_DAY_RET, to=MAX_TURNOVER):
    with np.errstate(all="ignore"):
        if getattr(D, "_parts_of", None) is not D.sd250:      # 밴드를 바꾸지 않는 한 한 번만 계산
            r1 = np.full(D.aclose.shape, np.nan)
            r1[1:] = D.aclose[1:] / D.aclose[:-1] - 1
            D._parts = 2 * 1.39 * D.sd250 / D.ma250, r1, D.val20 / D.mcap
            D._parts_of = D.sd250
        w, r1, turnover = D._parts
        return {"bw": w < bw, "day": r1 < day, "to": turnover < to}


def entry(D, k=K, bw=MAX_BANDWIDTH, day=MAX_DAY_RET, to=MAX_TURNOVER, **uni):
    p = parts(D, bw, day, to)
    return D.signals(k=k, **uni) & p["bw"] & p["day"] & p["to"]
