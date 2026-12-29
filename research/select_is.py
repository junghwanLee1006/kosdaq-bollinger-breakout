"""필터 적용 후 매도 규칙과 종목 순위를 표본내에서 확정한다."""
import _root
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from engine import Data, Exit, all_trades, portfolio, rank_score, stats, trade_stats
from strategy import entry

IS = ("2011-01-10", "2018-12-31")
EX = [Exit(band=1.39), Exit(band=0), Exit(band=-1.39), Exit(ma=60), Exit(ma=120)] + [Exit(trail=x) for x in (.10, .15, .20, .25, .30, .35, .40)] + \
     [Exit(days=n) for n in (60, 120, 250)] + [Exit(trail=x, days=250) for x in (.2, .25, .30, .35)] + [Exit(trail=.25, band=0), Exit(trail=.25, band=-1.39), Exit(trail=.25, stop=.15)]
RANK_EX = [Exit(trail=.25), Exit(trail=.30), Exit(trail=.25, days=250), Exit(trail=.30, days=250)]
_D = None


def init():
    global _D
    _D = Data(); _D.sig = entry(_D)


def job(a):
    kind, ex, rank = a
    seeds = range(16) if rank == "random" else [0]
    p = pd.DataFrame([stats(portfolio(_D, _D.sig, ex, *IS, rank=rank, seed=k)[0]) for k in seeds])
    o = dict(exit=str(ex), rank=rank)
    if kind == "exit":
        r = all_trades(_D, _D.sig, ex, *IS); o |= trade_stats(r.ret, r.days)
    return o | dict(P_CAGR=p.CAGR.mean(), P_min=p.CAGR.min(), P_max=p.CAGR.max(), P_MDD=p.MDD.mean(), P_Sh=p.Sharpe.mean())


if __name__ == "__main__":
    D = Data()
    for r in ("lowvol", "mom"):
        rank_score(D, r)
    s = entry(D); print("필터 후 연도별 신호", pd.Series(s.sum(1)).groupby(D.dates.year).sum().to_dict())
    with ProcessPoolExecutor(6, initializer=init) as ex:
        a = ex.map(job, [("exit", e, "random") for e in EX])
        b = ex.map(job, [("rank", e, r) for e in RANK_EX for r in ("value", "large", "small", "lowvol", "mom")])
        print(pd.DataFrame(a).round(2).to_string(index=False)); print(pd.DataFrame(b).round(2).to_string(index=False))
