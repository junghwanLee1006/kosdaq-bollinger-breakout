"""동결한 전략의 파라미터 민감도(시장별, 20종목, 신호 30% 무작위 누락 12회)."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import market_split as ms
from engine import Exit, all_trades, portfolio, stats, trade_stats
from strategy import entry

FINAL = ms.FINAL


def band(D, n):
    c = pd.DataFrame(D.aclose).rolling(n, min_periods=n)
    return c.mean().to_numpy(), c.std(ddof=0).to_numpy()


def job(a):
    group, label, m, kw, n, ex = a
    D = ms._D
    keep = D.ma250, D.sd250
    if n != 250:                                   # 밴드 기간을 바꾸면 필터와 중심선도 같은 기간으로
        D.ma250, D.sd250 = band(D, n)
    s = entry(D, **kw) & ms.market_mask(D, m)
    out = []
    for per, P in ms.PERIODS.items():
        r = all_trades(D, s, ex, *P)
        t = trade_stats(r.ret, r.days)
        p = pd.DataFrame([stats(portfolio(D, s, ex, *P, slots=20, rank="random", seed=k, skip=.3)[0]) for k in range(12)])
        out.append(dict(group=group, label=label, market=m, period=per, n=t["n"], avg=t["avg"], PF=t["PF"], CAGR=p.CAGR.mean(), MDD=p.MDD.mean(), Sharpe=p.Sharpe.mean()))
    D.ma250, D.sd250 = keep
    return out


if __name__ == "__main__":
    J = []
    for m in ("KOSPI", "KOSDAQ"):
        J += [("기간", str(n), m, {}, n, FINAL) for n in (150, 200, 300)]
        J += [("k", str(k), m, dict(k=k), 250, FINAL) for k in (.8, 1.0, 1.2, 1.39, 1.6, 2.0)]
        J += [("밴드폭 상한", f"{b:.1%}", m, dict(bw=b), 250, FINAL) for b in (.278, .347, .487, .556)]
        J += [("당일상승 상한", f"{b:.0%}", m, dict(day=b), 250, FINAL) for b in (.05, .10)]
        J += [("회전율 상한", f"{b:.1%}", m, dict(to=b), 250, FINAL) for b in (.005, .02)]
        J += [("최소거래대금", f"{v / 1e8:.0f}억", m, dict(min_value=v), 250, FINAL) for v in (5e8, 2e9, 5e9)]
        J += [("매도", str(e), m, {}, 250, e) for e in (Exit(band=0, trail=.2), Exit(band=0, trail=.3), Exit(band=.5, trail=.25), Exit(band=-.5, trail=.25))]
    with ProcessPoolExecutor(6, initializer=ms.init) as ex:
        r = pd.DataFrame([x for o in ex.map(job, J, chunksize=1) for x in o])
    r.to_csv("results_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    for m in ("KOSPI", "KOSDAQ"):
        print("####", m)
        print(r[r.market == m].pivot_table(index=["group", "label"], columns="period", values=["n", "avg", "PF", "CAGR", "MDD", "Sharpe"], sort=False).round(2).to_string())
