"""단기매매: 시장이 급락한 날, 추세가 살아 있는 종목의 과매도를 사서 며칠 안에 판다. 규칙은 2011-2018에서 고르고 2019-2026으로 확인한다."""
import _root
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE
from exit_engine import Trades
from exit_search import met
from short_lib import SLIP, Short, lag

IDX, Z = -.03, -1.0                       # 지수 3일 수익률, 종목 3일 하락(직전 60일 변동성 단위)
MARKETS = ("KOSDAQ", "KOSPI", "둘다")
EXITS = {"5일": dict(days=5), "3일": dict(days=3), "10일": dict(days=10), "5일+익절10": dict(days=5, tp=.10), "5일+익절15": dict(days=5, tp=.15), "5일+손절10": dict(days=5, sl=.10), "5일+손절15": dict(days=5, sl=.15),
         "5일+익절10손절10": dict(days=5, tp=.10, sl=.10), "10일+익절10": dict(days=10, tp=.10), "10일+익절15손절15": dict(days=10, tp=.15, sl=.15)}
SEEDS = 12
_X = {}


def zscore(S):
    with np.errstate(all="ignore"):
        sd = lag(pd.DataFrame(S.r1).rolling(60).std().to_numpy(), 3)
        return (S.C / lag(S.C, 3) - 1) / (sd * 3 ** .5)


def short_signal(S, z, market="둘다", idx=IDX, zmax=Z):
    D = S.D
    i3 = {m: (lambda x: x / lag(x, 3) - 1)(D.index[m].to_numpy())[:, None] for m in ("KOSPI", "KOSDAQ")}
    with np.errstate(all="ignore"):
        trend = S.U & (pd.DataFrame(S.above.astype(np.float32)).rolling(20, min_periods=1).max().to_numpy() > 0) & (S.C > D.ma250)
        s = trend & (z < zmax) & (np.where(D.kosdaq, i3["KOSDAQ"], i3["KOSPI"]) < idx)
    return s if market == "둘다" else s & (D.kosdaq if market == "KOSDAQ" else ~D.kosdaq)


def init():
    S = Short(); z = zscore(S)
    _X.update(D=S.D, rank=np.where(np.isfinite(z), -z, -9), **{m: Trades(S.D, sig=short_signal(S, z, m)) for m in MARKETS})


def job(a):
    m, x, slots, rank, slip = a
    X, D = _X[m], _X["D"]
    ex = X.exits(**EXITS[x], slip=slip)
    e = np.stack([X.simulate(ex, seed=k, slots=slots, slip=slip, rank=_X["rank"] if rank else None) for k in range(SEEDS)])
    s0, b = D.day("2011-01-10"), D.day("2019-01-01")
    r = dict(시장=m, 매도=x, 종목수=slots, 선택="많이빠진순" if rank else "무작위", 슬리피지=slip)
    for n, i, j in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
        q = met(e[:, i - s0:j - s0]); r |= {f"{n}_{k}": q[k] for k in ("CAGR", "MDD", "Sharpe")}
    k, ret = X.trade_returns(ex); post = X.t[k] >= b
    r |= dict(전_거래=int((~post).sum()), 후_거래=int(post.sum()), 전_평균=ret[~post].mean() * 100, 후_평균=ret[post].mean() * 100, 후_승률=(ret[post] > 0).mean() * 100)
    y = pd.DataFrame(e.T, index=D.dates[s0:]).resample("YE").last(); y = (y / y.shift(1).fillna(1.0) - 1).mean(axis=1) * 100
    return r | dict(투자일비율=(np.abs(np.diff(e, axis=1)) > 0).mean() * 100, year={q.year: round(v, 1) for q, v in y.items()})


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40)
    todo = [(m, x, n, k, SLIP) for m, x, n, k in itertools.product(MARKETS, EXITS, (10, 20), (False, True))] + [(m, "5일", 20, k, .005) for m in MARKETS for k in (False, True)]
    with ProcessPoolExecutor(12, initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, todo))
    r.drop(columns="year").round(3).to_csv("results_short.csv", index=False, encoding="utf-8-sig")
    r.to_pickle(CACHE / "short.pkl")
    print(r.drop(columns=["year"]).round(2).to_string())
    for m in MARKETS:
        q = r[(r.시장 == m) & (r.슬리피지 == SLIP)]; w = q.loc[q.전_Sharpe.idxmax()]
        print(m, "전반 최고:", w.매도, w.종목수, w.선택, w.year); w = q[(q.매도 == "5일") & (q.종목수 == 20) & (q.선택 == "무작위")].iloc[0]; print("   기본 5일/20/무작위:", w.year)
        print("   전후 순위상관", round(q[["전_Sharpe", "후_Sharpe"]].corr("spearman").iloc[0, 1], 2))
