"""계좌 추이 저장. 매주 방식은 월~금 다섯 요일 x 난수 6개(상위 30%를 무작위로 놓침), 매일 방식은 난수 12개."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_gap as G
from build_cache import CACHE

V = {"매일 20종목": (20, .5, False), "매주 10종목(50)": (10, .5, True), "매주 10종목(30)": (10, .3, True)}


def job(a):
    name, k = a; n, s, wk = V[name]; e, _, s0 = A.run(names=n, sell=s, when=A._G["wd"][k] if wk else None, ticks=1, extra=.001, seeds=6 if wk else 12)
    return name, k, e, s0, 1 - A._G["cash"] / e


if __name__ == "__main__":
    with ProcessPoolExecutor(4, initializer=G.init) as ex: R = list(ex.map(job, [(n, k) for n, v in V.items() for k in (range(5) if v[2] else (0,))]))
    D = A.Short().D; s0 = R[0][3]; o = {f"{n}|{'월화수목금'[k]}|{q}": e[q] for n, k, e, _, _ in R for q in range(len(e))}
    for n in V: o[f"주식비중 {n}"] = np.mean([h.mean(0) for x, _, _, _, h in R if x == n], 0) * 100
    for m in ("KOSPI", "KOSDAQ"): x = D.index[m].ffill().to_numpy()[s0:]; o[m] = x / x[0]
    d = pd.DataFrame(o, index=D.dates[s0:]); d.to_parquet(CACHE / "ml_curve.parquet"); print(d.shape, d.isna().sum().sum())
