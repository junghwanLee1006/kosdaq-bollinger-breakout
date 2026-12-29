"""거래대금 상한 조건 점검: 기준값 민감도, 나쁜 체결 가정, 돌파하지 않은 종목(대조군), 다른 시장(EXIT_MARKET=KOSPI)."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import exit_search as xs

INF = 1e15
_C = {}


def init():
    D = xs.Data(); _C.update(D=D, sig=xs.entry_signal(D))


def make(lo, hi, control):
    D, s = _C["D"], _C["sig"]
    with np.errstate(all="ignore"):
        band = (D.val20 >= lo) & (D.val20 < hi); s = s & band
        if control is None:
            return xs.Trades(D, sig=s)
        pool = D.universe(min_value=xs.MIN_VALUE, min_price=xs.MIN_PRICE) & np.isfinite(D.ma250) & ~_C["sig"] & band & (D.kosdaq if xs.MARKET == "KOSDAQ" else ~D.kosdaq) & (D.aclose / D.ma250 - 1 < xs.MAX_GAP) & (D.val20 / D.mcap < xs.MAX_TURNOVER)
    g, out = np.random.default_rng(control), np.zeros_like(s)
    for t in np.flatnonzero(s.any(1)):
        c = np.flatnonzero(pool[t]); out[t, g.choice(c, min(len(c), s[t].sum()), replace=False)] = True
    return xs.Trades(D, sig=out)


def job(a):
    name, lo, hi, control, rules, slip, mode = a
    X = make(lo, hi, control); D = X.D; s0, b = D.day("2011-01-10"), D.day("2019-01-01"); res = []
    for tp, sl in rules:
        ex = X.exits(tp=tp, sl=sl, slip=slip, mode=mode); e = np.stack([X.simulate(ex, seed=k, slip=slip) for k in range(16)])
        r = dict(조건=name, 매도=f"+{tp:.0%}/-{sl:.0%}")
        for n, i, z in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
            q = xs.met(e[:, i - s0:z - s0]); r |= {f"{n}_{k}": q[k] for k in ("CAGR", "MDD")}
        k, ret = X.trade_returns(ex); post = X.t[k] >= b; h = np.minimum(ex[0][k], D.T - 1) - X.i[k] + 1
        r |= dict(전체_최악=q["worst"], 거래=len(k), 전_승률=(ret[~post] > 0).mean() * 100, 후_승률=(ret[post] > 0).mean() * 100, 전_평균=ret[~post].mean() * 100, 후_평균=ret[post].mean() * 100, 보유중앙=np.median(h))
        y = pd.DataFrame(e.T, index=D.dates[s0:]).resample("YE").last(); y = (y / y.shift(1).fillna(1.0) - 1).mean(axis=1) * 100
        res.append(r | dict(year={q.year: round(v) for q, v in y.items()}))
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 30)
    R = [(.1, .3), (.2, .3)] if xs.MARKET == "KOSDAQ" else [(.2, .3), (.4, .3)]
    C = 1.65e9
    todo = [("전체", 0, INF, None, R, .002, "touch")] + [(f"<{h/1e8:.4g}억", 0, h, None, R, .002, "touch") for h in (7e8, 1e9, C, 2.5e9, 4e9)] + [(">16.5억", C, INF, None, R, .002, "touch")]
    todo += [("<16.5억 슬립0.5%", 0, C, None, R, .005, "touch"), ("<16.5억 슬립1%", 0, C, None, R, .01, "touch"), ("<16.5억 종가확인후시가", 0, C, None, R, .005, "close"), ("전체 슬립1%", 0, INF, None, R, .01, "touch")]
    todo += [(f"대조군{c} <16.5억", 0, C, c, R, .002, "touch") for c in (1, 2, 3)]
    with ProcessPoolExecutor(7, initializer=init) as ex:
        z = pd.DataFrame(sum(ex.map(job, todo), []))
    z.drop(columns="year").round(3).to_csv(f"results_value_filter_{xs.MARKET.lower()}.csv", index=False, encoding="utf-8-sig")
    print(xs.MARKET); print(z.drop(columns="year").round(1).to_string(index=False))
    for n in ("전체", "<16.5억"):
        for _, q in z[z.조건 == n].iterrows(): print(n, q.매도, q.year)
