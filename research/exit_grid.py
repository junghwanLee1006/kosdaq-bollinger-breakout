"""매도 규칙 비교. 표본내(2011-2018) 결과만 출력한다. 종목 선택은 무작위 5회 평균(순위 효과 제거)."""
import _root
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from engine import Data, Exit, all_trades, portfolio, stats, trade_stats

IS = ("2011-01-10", "2018-12-31")
GRID = [Exit(band=b) for b in (1.39, 1.0, .5, 0, -.5, -1.0)] + [Exit(ma=m) for m in (20, 60, 120)] + \
       [Exit(trail=x) for x in (.10, .15, .20, .25, .30, .40)] + [Exit(days=n) for n in (20, 60, 120, 250)] + \
       [Exit(stop=.10, target=.20), Exit(stop=.10, target=.50), Exit(stop=.10, band=0), Exit(stop=.15, band=0),
        Exit(trail=.25, band=0), Exit(trail=.30, band=0), Exit(trail=.30, stop=.15)]
_D = None


def init():
    global _D
    _D = Data()
    _D.sig = _D.signals()


def job(ex):
    r = all_trades(_D, _D.sig, ex, *IS)
    out = dict(rule=str(ex), **trade_stats(r.ret, r.days))
    ps = [stats(portfolio(_D, _D.sig, ex, *IS, slots=20, rank="random", seed=s)[0]) for s in range(5)]
    for k in ("CAGR", "MDD", "Sharpe"):
        out["P_" + k] = np.mean([p[k] for p in ps])
    out["P_min"], out["P_max"] = min(p["CAGR"] for p in ps), max(p["CAGR"] for p in ps)
    return out


if __name__ == "__main__":
    t = time.time()
    D = Data()
    for m in (20, 60, 120):
        D.ma(m)
    with ProcessPoolExecutor(8, initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, GRID))
    print(r.round(2).to_string(index=False))
    i = D.index.loc[IS[0]:IS[1]]
    for c in i:
        print(c, {k: round(v, 2) for k, v in stats(i[c]).items()})
    print(f"{time.time() - t:.0f}s", file=sys.stderr)
