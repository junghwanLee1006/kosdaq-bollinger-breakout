"""모델 설정을 하나씩 바꿔 지금 설정과 견준다. 지금 설정은 처음에 정한 값이고 다른 값과 견준 적이 없었다.
실행: python research/ml_settings.py train 1 (모델 번호 1로 20일 예측만 학습, 약 7분) | python research/ml_settings.py (비교표, 약 30초)
지금: 나무 150개, 학습률 .05, 잎 31개, 잎마다 최소 1,000행, 표본 30만 행. 나머지는 그대로 두고 하나씩만 반쯤 또는 두 배쯤으로 바꾼다.
통과 기준(결과를 보기 전에 정했다): 그날 순위와 이후 20일 수익률 순위의 상관이 2013~18년과 2019~26년 모두 지금보다 .005 넘게 높고, 매수 신호 종목의 상위 20%가 지금보다 못하지 않을 것.
  통과한 설정만 예측 기간 3가지와 모델 6개로 다시 학습해 계좌로 확인한다. 통과한 것이 없으면 지금 설정을 그대로 쓴다.
모델 번호만 다른 지금 설정(2~6번)도 함께 재서, 설정이 아니라 표본 운으로 생기는 차이가 어느 정도인지 본다."""
import _root
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from build_cache import CACHE

OUT = CACHE / "ml_settings"; WORKERS = 12; H = 20
KIND = {"잎 15개": ("leaf15", dict(max_leaf_nodes=15)), "잎 63개": ("leaf63", dict(max_leaf_nodes=63)), "나무 75개": ("tree75", dict(max_iter=75)), "나무 300개": ("tree300", dict(max_iter=300)),
        "잎 최소 200행": ("min200", dict(min_samples_leaf=200)), "잎 최소 5,000행": ("min5000", dict(min_samples_leaf=5000)), "표본 10만 행": ("row100", dict(rows=100_000)), "표본 90만 행": ("row900", dict(rows=900_000))}
PER = {"2013~18": (2013, 2019), "2019~26": (2019, 2027), "2022~26": (2022, 2027)}
ld = lambda n: np.load(CACHE / f"ml_{n}.npy", mmap_mode="r")


def fit(a):
    """short_ml.fit과 같고, 모델 설정과 표본 수만 다르다."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    kind, y, seed = a; q = dict(max_iter=150, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=1000, l2_regularization=10., random_state=0, rows=300_000) | (KIND[kind][1] if kind else {}); rows = q.pop("rows")
    X, t, yb, ret, end = ld("X"), np.asarray(ld("tj")[:, 0]), ld("ybeg"), ld(f"ret_{H}"), ld(f"end_{H}"); cut = yb[y - 2011]
    a0, a1, b0, b1 = np.searchsorted(t, [yb[0], cut - H - 2, cut, yb[y - 2010]]); r = np.where(np.asarray(end[a0:a1]) < cut, np.asarray(ret[a0:a1]), np.nan)
    z = pd.Series(r).groupby(t[a0:a1]).rank(pct=True).to_numpy(np.float32); g = np.random.default_rng(y + 1000 * seed); k = np.flatnonzero(np.isfinite(z)); k = np.sort(g.choice(k, min(len(k), rows), replace=False))
    return a, HistGradientBoostingRegressor(**q).fit(np.asarray(X[a0 + k]), z[k] - .5).predict(np.asarray(X[b0:b1])).astype(np.float32)


def train(seed):
    t0 = time.time(); t = np.asarray(ld("tj")[:, 0]); yb = ld("ybeg"); years = range(2013, 2027); P = {k: np.full(len(t), np.nan, np.float32) for k in KIND}
    jobs = sorted(((k, y, seed) for k in KIND for y in years), key=lambda a: -(KIND[a[0]][1].get("rows", 3e5) * KIND[a[0]][1].get("max_iter", 150)))         # 오래 걸리는 것부터
    with ProcessPoolExecutor(WORKERS) as ex:
        same = ex.submit(fit, (None, 2020, seed))
        for i, (k, y, _), v in ((i, *r) for i, r in enumerate(ex.map(fit, jobs))):
            P[k][slice(*np.searchsorted(t, yb[y - 2011:y - 2009]))] = v
            if i % 28 == 27: print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}초", flush=True)
        d = np.abs(same.result()[1] - ld(f"score_{H}{seed:03d}")[slice(*np.searchsorted(t, yb[2020 - 2011:2020 - 2009]))]).max(); print(f"지금 설정으로 다시 학습한 2020년 예측과 저장된 예측의 최대 차이 {d:.1e}")
    for k, v in P.items(): np.save(OUT / f"{KIND[k][0]}_{seed}.npy", v)


def measure(S, base):
    """S: {이름: 행마다의 예측}, base: {이름: 견줄 상대}. 코스닥 대상 종목에서 잰다."""
    import final_strategy3 as F
    D = F.Data(); t, j = ld("tj").T; yr = D.dates.year.to_numpy()[t]; w = np.asarray(ld("X")[:, -1] > 0) & (yr >= 2013); t, j, yr = np.asarray(t[w]), np.asarray(j[w]), yr[w]; N = D.aclose.shape[1]
    r20, r40 = ld(f"ret_{H}")[w], np.load(CACHE / "ml_long" / "ml_ret_40.npy", mmap_mode="r")[w]; e20, e40 = ((v - pd.Series(v).groupby(t).transform("mean")).to_numpy() * 100 for v in (r20, r40)); ok = np.isfinite(r20)
    rk = lambda v: pd.Series(np.where(ok, v, np.nan)).groupby(t).rank(pct=True).to_numpy(); b = rk(r20); ct, cj, _ = F.candidates(D); sig = np.isin(t.astype(np.int64) * N + j, ct.astype(np.int64) * N + cj); qt = (D.dates.year.to_numpy() * 4 + D.dates.quarter.to_numpy()); day = np.unique(t[ok]); dy = D.dates.year.to_numpy()[day]
    ic, row = {}, {}
    for n, v in S.items():
        s = rk(v[w]); f = ok & np.isfinite(s); g = pd.DataFrame(dict(t=t[f], a=s[f], b=b[f])); g[["a", "b"]] -= g.groupby("t")[["a", "b"]].transform("mean"); g = g.assign(ab=g.a * g.b, aa=g.a ** 2, bb=g.b ** 2).groupby("t")[["ab", "aa", "bb"]].sum(); ic[n] = (g.ab / np.sqrt(g.aa * g.bb)).reindex(day); o = {}
        full = pd.Series(v[w]).groupby(t).rank(pct=True).to_numpy()
        for p, (y0, y1) in PER.items():
            m = (yr >= y0) & (yr < y1); q = m & sig & np.isfinite(e40) & np.isfinite(full); o["상관", p] = ic[n][(dy >= y0) & (dy < y1)].mean(); o["상위 10%, 20일", p] = e20[m & f & (s > .9)].mean(); o["신호 상위 20%, 40일", p] = e40[q & (full >= np.quantile(full[q], .8))].mean()
        row[n] = o
    for n, m in base.items():                                                                # 분기 평균의 차이로 t값을 낸다. 20일 수익률이 겹치는 것을 피하려는 것이다
        d = (ic[n] - ic[m]).groupby(qt[day]).mean(); row[n]["상관 차이", "평균"] = d.mean(); row[n]["상관 차이", "t값"] = d.mean() / (d.std() / len(d) ** .5)
    r = pd.DataFrame(row).T; r.columns = pd.MultiIndex.from_tuples(r.columns); return r


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); OUT.mkdir(exist_ok=True)
    if "train" in sys.argv: train(int(sys.argv[2]))
    else:
        seeds = [s for s in range(1, 7) if all((OUT / f"{g}_{s}.npy").exists() for g, _ in KIND.values())]; old = lambda s: np.asarray(ld(f"score_{H}{s:03d}")); avg = lambda f: sum(f(s) for s in seeds) / len(seeds)
        S = {"지금": avg(old)} | {k: avg(lambda s: np.load(OUT / f"{g}_{s}.npy")) for k, (g, _) in KIND.items()} | {f"지금, 모델 {s}번": old(s) for s in range(2, 7)}
        r = measure(S, {n: "지금" for n in S if n != "지금"}); r.round(4).to_csv("results_ml_settings.csv", encoding="utf-8-sig"); print("모델 번호", seeds); print(r.round(4).to_string())
