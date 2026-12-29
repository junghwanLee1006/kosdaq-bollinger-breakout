"""고정 보유기간 백테스트: 돌파 다음 날 시가 매수, N거래일 보유 후 다음 날 시가 매도(시장별 밴드 배수 지정)."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import market_split as ms
from engine import COMMISSION, SLIPPAGE, Exit, all_trades, portfolio, stats, trade_stats
from strategy import entry, parts

HOLDS = (3, 5, 10, 20, 60)
KS = (1.56, 1.65)
MODES = {"필터적용": {}, "돌파만": ms.OFF}


def last_close(D):
    if not hasattr(D, "_lc"):
        D._lc = pd.DataFrame(D.aclose).ffill().to_numpy()
    return D._lc


def control(D, r, s, m, mode):
    """각 거래와 같은 날 사고 같은 날 판, 같은 시장·같은 조건(250일선 위)의 비돌파 종목 평균 수익률(비용 동일)."""
    lc = last_close(D)
    with np.errstate(invalid="ignore"):
        pool = D.universe() & ms.market_mask(D, m) & ~s & (D.aclose > D.ma250)
        if mode == "필터적용":
            p = parts(D)
            pool &= p["bw"] & p["day"] & p["to"]
    memo = {}
    for i, x in {*zip(r.t_in, r.t_out)}:
        c = np.flatnonzero(pool[i - 1] & np.isfinite(D.aopen[i]))
        if len(c) >= 5:
            o = D.aopen[x, c]
            px = np.where(np.isfinite(o), o, lc[x, c]) * (1 - SLIPPAGE) * (1 - COMMISSION - D.tax[x])
            memo[i, x] = (px / (D.aopen[i, c] * (1 + SLIPPAGE) * (1 + COMMISSION)) - 1).mean()
    return np.array([memo.get(q, np.nan) for q in zip(r.t_in, r.t_out)])


def boot(v, month, seed=0):
    g = pd.Series(v).groupby(np.asarray(month)).agg(["sum", "count"]).to_numpy()
    b = g[np.random.default_rng(seed).integers(0, len(g), (2000, len(g)))].sum(1)
    return np.percentile(b[:, 0] / b[:, 1] * 100, [2.5, 97.5])


def job(a):
    m, k, mode, h = a
    D = ms._D
    s = ms.cached((m, k, mode), lambda: entry(D, k=k, **MODES[mode]) & ms.market_mask(D, m))
    ex, out = Exit(days=h), []
    for per, P in ms.PERIODS.items():
        r = all_trades(D, s, ex, *P)
        r = r[r.closed.astype(bool)].reset_index(drop=True)
        t = trade_stats(r.ret, r.days)
        e = r.ret.to_numpy() - control(D, r, s, m, mode)
        mon = D.dates[r.t_in].to_period("M")
        lo, hi = boot(r.ret.to_numpy(), mon)
        elo, ehi = boot(e, mon)
        p = pd.DataFrame([stats(portfolio(D, s, ex, *P, slots=20, rank="random", seed=q, skip=.3)[0]) for q in range(16)])
        cost = ((1 - SLIPPAGE) * (1 - COMMISSION - D.tax[r.t_out]) / ((1 + SLIPPAGE) * (1 + COMMISSION)))
        out.append(dict(market=m, k=k, mode=mode, hold=h, period=per, n=t["n"], win=t["win"], avg=t["avg"], ci_lo=lo, ci_hi=hi, med=t["med"],
                        gross=((1 + r.ret) / cost - 1).mean() * 100, avg_win=t["avg_win"], avg_loss=t["avg_loss"], PF=t["PF"],
                        excess=np.nanmean(e) * 100, ex_lo=elo, ex_hi=ehi, CAGR=p.CAGR.mean(), p10=p.CAGR.quantile(.1), p90=p.CAGR.quantile(.9), MDD=p.MDD.mean()))
    return out


if __name__ == "__main__":
    J = [(m, k, mode, h) for m in ("KOSPI", "KOSDAQ") for k in KS for mode in MODES for h in HOLDS]
    with ProcessPoolExecutor(12, initializer=ms.init) as ex:
        r = pd.DataFrame([x for o in ex.map(job, J, chunksize=1) for x in o])
    r.to_csv("results_hold_days.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    for (m, k), g in r.groupby(["market", "k"]):
        print(f"\n#### {m} {k}σ")
        print(g.drop(columns=["market", "k"]).sort_values(["mode", "period", "hold"]).round(2).to_string(index=False))
