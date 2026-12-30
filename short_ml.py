"""종목 단기 예측 모델(전진 분석). 매년 초, 그때까지의 자료만으로 다시 학습해 그 해의 점수를 매긴다.
학습 표본을 달리한 모델 여러 개(SEEDS)의 예측을 평균한다. 결과: cache/ml_score_{h}.npy (모델별 예측은 ml_score_{h}{seed:03d}.npy)"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from build_cache import CACHE
from short_lib import Short, lag

HS = (3, 5, 10, 20)
MIN_VALUE, MIN_PRICE = 3e8, 1000                       # 유니버스: 20일 평균 거래대금 3억원 이상, 종가 1,000원 이상(2026-12-22에 500원에서 변경)
SEEDS = range(1, 7)                                      # 모델 6개를 평균한다. 하나만 쓰면 학습 표본 운에 따라 결과가 크게 갈린다
WORKERS = 11


def features(S):
    """값은 소수 10자리에서 반올림한다. 수정주가 계수는 나중에 일어날 액면분할·감자로 정해지는데, 그 곱셈의 끝자리 오차로 동점 순위가 갈리면 미래 정보가 새기 때문이다."""
    D, C, O, H, L = S.D, S.C, S.O, S.H, S.L; rd = lambda x: np.round(x, 10)
    P = lag(C, 1); r = rd(C / P - 1); on, day = rd(O / P - 1), rd(C / O - 1); V = D.value
    roll = lambda x, n, f="mean", m=None: getattr(pd.DataFrame(x).rolling(n, min_periods=m or max(2, n * 3 // 4)), f)().to_numpy()
    rng = rd(np.where(H > L, (C - L) / (H - L), .5)); v20 = D.val20; sd20, sd60 = roll(r, 20, "std"), roll(r, 60, "std"); m20 = roll(C, 20)
    F = {f"r{n}": C / lag(C, n) - 1 for n in (1, 2, 3, 5, 10, 20, 60, 120, 249)}
    F |= dict(on1=on, day1=day, on5=roll(on, 5, "sum"), day5=roll(day, 5, "sum"), on20=roll(on, 20, "sum"), day20=roll(day, 20, "sum"), pos1=rng, pos5=roll(rng, 5), sd20=sd20, sd60=sd60, sdr=sd20 / sd60, max20=roll(r, 20, "max"), min20=roll(r, 20, "min"),
              vr1=V / v20, vr5=roll(V, 5) / roll(V, 60), turn=v20 / D.mcap, mcap=D.mcap, val=v20, price=D.rawclose, illiq=roll(np.abs(r) / np.where(V > 0, V / 1e10, np.nan), 20), hl20=roll(H / L - 1, 20), hi20=C / roll(H, 20, "max") - 1, hi250=C / roll(C, 250, "max") - 1,
              z250=(C - D.ma250) / D.sd250, z20=(C - m20) / roll(C, 20, "std"), rz1=r / sd60, rz5=(C / lag(C, 5) - 1) / sd60, upv=roll(np.where(r > 0, V, 0), 20) / v20)
    return {k: rd(x) for k, x in F.items()}


def table(S, first=0):
    """first번째 거래일부터의 지표 순위표와 그 줄의 (날짜, 종목). 날짜는 first를 0으로 센다."""
    D = S.D
    with np.errstate(all="ignore"):
        U = (D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE) & S.trade)[first:]
        t, j = np.nonzero(U); F = features(S)
        X = np.empty((len(t), len(F) + 1), np.float32)

        def put(kx):                                                    # 열마다 독립이라 스레드로 나눠 계산
            X[:, kx[0]] = pd.DataFrame(np.where(U, kx[1][first:], np.nan)).rank(axis=1, pct=True).to_numpy(np.float32)[t, j]
        with ThreadPoolExecutor(5) as ex: list(ex.map(put, enumerate(F.values())))
        X[:, -1] = D.kosdaq[first:][t, j]
    return X, np.stack([t, j], 1).astype(np.int32), [*F, "kosdaq"]


def build():
    S = Short(); D = S.D; X, tj, names = table(S)
    np.save(CACHE / "ml_X.npy", X); np.save(CACHE / "ml_tj.npy", tj)
    np.save(CACHE / "ml_ybeg.npy", np.array([D.day(f"{y}-01-01") for y in range(2011, D.dates[-1].year + 2)]))      # 해마다의 첫 거래일. 자료의 마지막 해까지 자동으로 늘어난다
    pd.Series(names).to_csv(CACHE / "ml_names.csv", index=False)
    print("표본", X.shape)


def label(hs):
    """t+1일 시가에 사서 h일 뒤 시가에 팔 때의 수익률과, 그 매도가 실제로 이루어지는 날(거래정지면 재개일)."""
    S = Short(); D = S.D; t, j = np.load(CACHE / "ml_tj.npy").T; a = np.minimum(t + 1, D.T - 1)
    for h in hs:
        b = np.minimum(t + 1 + h, D.T - 1); y = np.where((t + 1 + h < D.T) & S.can_open[a, j], S.so[b, j] / S.O[a, j] - 1, np.nan)
        np.save(CACHE / f"ml_ret_{h}.npy", y.astype(np.float32)); np.save(CACHE / f"ml_end_{h}.npy", S.so_i[b, j].astype(np.int32))


def learn(a):
    """y년에 쓸 h일 모델 하나. 그 해 첫 거래일 전에 결과가 나온 표본만 배운다."""
    y, h, seed = a
    X, tj, yb, ret, end = (np.load(CACHE / f"ml_{n}.npy", mmap_mode="r") for n in ("X", "tj", "ybeg", f"ret_{h}", f"end_{h}")); t = np.asarray(tj[:, 0]); cut = yb[y - 2011]
    a0, a1 = np.searchsorted(t, [yb[0], cut - h - 2])
    r = np.where(np.asarray(end[a0:a1]) < cut, np.asarray(ret[a0:a1]), np.nan)                # 거래정지로 매도가 그 해 초 뒤로 밀린 표본은 아직 결과를 모르므로 뺀다
    z = pd.Series(r).groupby(t[a0:a1]).rank(pct=True).to_numpy(np.float32)                    # 정답은 같은 날 종목끼리의 수익률 순위
    g = np.random.default_rng(y + 1000 * seed); k = np.flatnonzero(np.isfinite(z)); k = np.sort(g.choice(k, min(len(k), 300_000), replace=False))
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=1000, l2_regularization=10., random_state=0).fit(np.asarray(X[a0 + k]), z[k] - .5)


def fit(a):
    y = a[0]; X, tj, yb = (np.load(CACHE / f"ml_{n}.npy", mmap_mode="r") for n in ("X", "tj", "ybeg")); b0, b1 = np.searchsorted(np.asarray(tj[:, 0]), yb[y - 2011:y - 2009])
    return learn(a).predict(np.asarray(X[b0:b1])).astype(np.float32) if b1 > b0 else np.empty(0, np.float32)


def train(hs):
    t0 = time.time(); label(hs); t = np.load(CACHE / "ml_tj.npy", mmap_mode="r")[:, 0]; yb = np.load(CACHE / "ml_ybeg.npy"); years = range(2013, 2011 + len(yb) - 1)
    with ProcessPoolExecutor(WORKERS) as ex:
        job = {(h, s): {y: ex.submit(fit, (y, h, s)) for y in years} for s in SEEDS for h in hs}
        for (h, s), v in job.items():
            p = np.full(len(t), np.nan, np.float32)
            for y, r in v.items(): p[slice(*np.searchsorted(t, yb[y - 2011:y - 2009]))] = r.result()
            np.save(CACHE / f"ml_score_{h}{s:03d}.npy", p); print(f"{h}일 모델 {s}번 {time.time() - t0:.0f}초", flush=True)
    for h in hs: np.save(CACHE / f"ml_score_{h}.npy", np.mean([np.load(CACHE / f"ml_score_{h}{s:03d}.npy") for s in SEEDS], 0))


if __name__ == "__main__":                                                  # 예: python short_ml.py build 5 10 20 (지표 약 30초, 학습 약 15분)
    if "build" in sys.argv: build()
    train([h for h in HS if str(h) in sys.argv])
