"""찾은 진입 규칙(rules.json)에 매도 규칙을 붙여 거래·포트폴리오 단위로 평가한다. 매도 규칙은 2011-2018에서만 고른다."""
import _root
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE
from engine import Data, Exit, all_trades, portfolio, stats, trade_stats
from features import SLIP
from find_rules import mask
from strategy import entry

IS, OOS = ("2011-01-10", "2018-12-31"), ("2019-01-02", "2026-12-07")
EXITS = [Exit(days=n) for n in (20, 40, 60, 90, 120, 180, 250)] + [Exit(trail=x) for x in (.15, .25, .35)] + [Exit(band=0), Exit(ma=60), Exit(ma=120), Exit(band=0, trail=.25),
         Exit(days=60, stop=.10), Exit(days=120, stop=.15), Exit(days=120, stop=.25), Exit(days=120, trail=.25), Exit(days=120, target=.30)]
_D = _S = None


def init():
    global _D, _S
    _D, _S = Data(), pd.read_parquet(CACHE / "signals.parquet")


def rows(m, kind):
    s = _S[_S.market == m]
    R = {r["year"]: r["rule"] for r in json.load(open("rules.json", encoding="utf-8")) if r["market"] == m}
    if kind == "돌파만":
        return s
    if kind == "전진규칙":                                    # 해마다 그 전 데이터로 찾은 규칙
        y = s.date.dt.year
        return pd.concat([s[y == k][mask(s[y == k], r)] for k, r in R.items() if k])
    n = 2 if kind.startswith("앞2개") else 4
    s = s[mask(s, R[None][:n])]
    if "흑자" in kind:
        s = s[s["영업이익/시총"] > 0]
    if "순익" in kind:
        s = s[s["순이익/시총"] > 0]
    return s


def signal(m, kind):
    if kind == "이전전략":
        return entry(_D) & (_D.kosdaq if m == "KOSDAQ" else ~_D.kosdaq)
    x, out = rows(m, kind), np.zeros(_D.aclose.shape, bool)
    out[x.t, x.j] = True
    return out


def job(a):
    m, kind, ex, P, slots, slip, seeds = a
    s = signal(m, kind)
    r = all_trades(_D, s, ex, *P, slip=slip)
    E = [portfolio(_D, s, ex, *P, slots=slots, rank="random", seed=k, skip=.3, slip=slip)[0] for k in range(seeds)]
    p, t = pd.DataFrame([stats(e) for e in E]), trade_stats(r.ret, r.days)
    y = pd.concat([e.resample("YE").last().pipe(lambda v: v / v.shift(1).fillna(1.0) - 1) for e in E], axis=1).mean(axis=1) * 100
    return dict(market=m, kind=kind, exit=str(ex), period="IS" if P == IS else "OOS" if P == OOS else P[0][:4] + "~", slots=slots, slip=slip, n=t["n"], win=t["win"], avg=t["avg"], med=t["med"], PF=t["PF"], days=t["days"],
                CAGR=p.CAGR.mean(), p10=p.CAGR.quantile(.1), p90=p.CAGR.quantile(.9), MDD=p.MDD.mean(), Sharpe=p.Sharpe.mean(), yearly={i.year: round(v, 1) for i, v in y.items()})


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
    old = Exit(band=0, trail=.25)
    with ProcessPoolExecutor(12, initializer=init) as pool:
        run = lambda J: pd.DataFrame(pool.map(job, J, chunksize=1))
        g = run([(m, "규칙", e, P, 20, SLIP, 16) for m in ("KOSDAQ", "KOSPI") for e in EXITS for P in (IS, OOS)])
        best, J = {}, []
        for m in ("KOSDAQ", "KOSPI"):
            x = g[(g.market == m) & (g.period == "IS")]
            best[m] = EXITS[[str(e) for e in EXITS].index(x.loc[x.Sharpe.idxmax(), "exit"])]
            for P in (IS, OOS):
                J += [(m, k, best[m], P, 20, SLIP, 24) for k in ("규칙", "앞2개", "돌파만")] + [(m, "이전전략", old, P, 20, SLIP, 24)]
                J += [(m, "규칙", best[m], P, n, SLIP, 24) for n in (10, 30)] + [(m, "규칙", best[m], P, 20, .005, 16)]
            J += [(m, k, best[m], OOS, 20, SLIP, 24) for k in ("전진규칙", "규칙+흑자", "규칙+순익", "앞2개+순익")]
            J += [(m, k, best[m], ("2016-04-01", "2018-12-31"), 20, SLIP, 16) for k in ("규칙", "규칙+흑자", "규칙+순익")]
        f = run(J)
    c = ["n", "win", "avg", "med", "PF", "days", "CAGR", "p10", "p90", "MDD", "Sharpe"]
    D = Data()
    for m in ("KOSDAQ", "KOSPI"):
        print(f"\n######## {m}  표본내 최고 매도 규칙: {best[m]}")
        print(g[g.market == m].pivot_table(index="exit", columns="period", values=["avg", "PF", "CAGR", "MDD", "Sharpe"], sort=False).round(2).to_string())
        x = f[f.market == m]
        print(x.set_index(["kind", "period", "slots", "slip"])[c].round(2).to_string())
        for P in (IS, OOS):
            print("지수", P[0][:4], {k: round(float(v), 2) for k, v in stats(D.index[m].loc[P[0]:P[1]]).items()})
        q = x[(x.slots == 20) & (x.slip == SLIP) & x.period.isin(["IS", "OOS"])]
        e = D.index[m].resample("YE").last(); iy = ((e / e.shift(1) - 1) * 100).round(1); iy.index = iy.index.year
        Y = {k: {**{}, **{a: b for z in q[q.kind == k].yearly for a, b in z.items()}} for k in q.kind.unique()}
        print(pd.DataFrame(Y | {"지수": iy}).loc[2011:].T.to_string())
    pd.concat([g, f]).drop(columns="yearly").to_csv("results_new_rules.csv", index=False, encoding="utf-8-sig")
