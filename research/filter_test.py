"""진입 필터 비교(표본내 2011-2018만). 매도는 표본내 상위였던 두 규칙으로 고정."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from engine import Data, Exit, all_trades, portfolio, stats, trade_stats

IS = ("2011-01-10", "2018-12-31")
EXITS = [Exit(trail=.30), Exit(days=250)]


def filters(D):
    """모두 t일 종가까지의 정보만 사용."""
    c = pd.DataFrame(D.aclose)
    with np.errstate(all="ignore"):
        up = D.ma250 + 1.39 * D.sd250
        above = pd.DataFrame((D.aclose > up).astype(np.float32))
        recent = lambda n: above.shift(1).rolling(n, min_periods=1).max().to_numpy() == 0
        cv = D.sd250 / D.ma250
        ret1 = (c / c.shift(1) - 1).to_numpy()
        val = pd.DataFrame(np.load(D_VAL)) if D_VAL else None
        idx = D.index.ffill()
        reg = {n: np.where(D.kosdaq, *[(idx[k] > idx[k].rolling(n).mean()).to_numpy()[:, None] for k in ("KOSDAQ", "KOSPI")]) for n in (60, 120, 200)}
        F = {
            "none": np.ones(D.aclose.shape, bool),
            "first60": recent(60), "first120": recent(120),
            "regime60": reg[60], "regime120": reg[120], "regime200": reg[200],
            "mcap>=3000억": D.mcap >= 3e11, "mcap>=1조": D.mcap >= 1e12,
            "cv<0.15": cv < .15, "cv<0.10": cv < .10, "cv>=0.15": cv >= .15,
            "ma250 up": (D.ma250 > pd.DataFrame(D.ma250).shift(20).to_numpy()),
            "ma250 down": (D.ma250 <= pd.DataFrame(D.ma250).shift(20).to_numpy()),
            "day ret<7%": ret1 < .07, "day ret>=7%": ret1 >= .07,
            "turnover<0.5%": D.val20 / D.mcap < .005, "turnover<1%": D.val20 / D.mcap < .01, "turnover>=2%": D.val20 / D.mcap >= .02,
        }
    return F


D_VAL = None
_D = None


def init():
    global _D
    _D = Data()
    _D.F = filters(_D)
    _D.sig = _D.signals()


def job(a):
    name, i = a
    s = _D.sig & _D.F[name]
    r = all_trades(_D, s, EXITS[i], *IS)
    p = [stats(portfolio(_D, s, EXITS[i], *IS, rank="random", seed=k)[0]) for k in range(8)]
    return dict(filter=name, exit=str(EXITS[i]), **trade_stats(r.ret, r.days), P_CAGR=np.mean([x["CAGR"] for x in p]),
                P_min=min(x["CAGR"] for x in p), P_MDD=np.mean([x["MDD"] for x in p]), P_Sh=np.mean([x["Sharpe"] for x in p]))


if __name__ == "__main__":
    names = ["none", "first60", "first120", "regime60", "regime120", "regime200", "mcap>=3000억", "mcap>=1조", "cv<0.15", "cv<0.10", "cv>=0.15",
             "ma250 up", "ma250 down", "day ret<7%", "day ret>=7%", "turnover<0.5%", "turnover<1%", "turnover>=2%"]
    with ProcessPoolExecutor(6, initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, [(n, i) for i in range(2) for n in names]))
    print(r.round(2).to_string(index=False))
