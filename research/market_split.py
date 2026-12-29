"""코스피/코스닥 분리 분석. 규칙은 전체 시장 표본내에서 동결한 것을 그대로 쓰고, 시장별 표본내/표본외를 비교한다."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from engine import Data, Exit, all_trades, portfolio, stats, trade_stats
from strategy import K, entry, parts

PERIODS = {"IS": ("2011-01-10", "2018-12-31"), "OOS": ("2019-01-02", "2026-12-07")}
FINAL = Exit(band=0, trail=.25)
EXITS = [FINAL, Exit(band=0), Exit(band=-1.39), Exit(band=K), Exit(ma=120), Exit(trail=.15), Exit(trail=.25), Exit(trail=.35), Exit(days=120), Exit(days=250)]
OFF = dict(bw=9, day=9, to=9)
FILTERS = {"필터없음": OFF, "밴드폭만": OFF | dict(bw=.417), "급등제외만": OFF | dict(day=.07), "회전율만": OFF | dict(to=.01), "3개 모두": {}}
_D = None


def init():
    global _D
    _D = Data()
    _D.memo = {}


def cached(key, make):
    if key not in _D.memo:
        _D.memo[key] = make()
    return _D.memo[key]


def event_test(D, m, per, h):
    """신호 후 h거래일 수익률 - 같은 날·같은 시장·같은 필터(250일선 위) 비돌파 종목 평균. 월별로 묶고 겹침은 Newey-West로 보정."""
    c = pd.DataFrame(D.aclose).ffill().to_numpy()
    fwd = np.full(c.shape, np.nan)
    fwd[:-h - 1] = c[h + 1:] / D.aopen[1:-h] - 1
    p, s = parts(D), entry(D) & market_mask(D, m)
    with np.errstate(invalid="ignore"):
        pool = D.universe() & p["bw"] & p["day"] & p["to"] & market_mask(D, m) & ~s & (D.aclose > D.ma250) & np.isfinite(fwd)
    cnt = pool.sum(1)
    base = np.where(cnt >= 5, np.where(pool, fwd, 0).sum(1) / np.maximum(cnt, 1), np.nan)
    a, b = D.day(PERIODS[per][0]), D.day(PERIODS[per][1], "right")
    t, j = np.nonzero(s[a:b]); t += a
    e = pd.Series(fwd[t, j] - base[t], index=t).dropna()
    x = e.groupby(D.dates[e.index].to_period("M")).mean().to_numpy()
    u, L = x - x.mean(), max(1, round(h / 20))
    v = (u @ u + 2 * sum((1 - q / (L + 1)) * (u[q:] @ u[:-q]) for q in range(1, L + 1))) / len(x) ** 2
    return dict(market=m, period=per, h=h, n=len(e), excess=e.mean() * 100, excess_med=e.median() * 100, monthly=x.mean() * 100, t=x.mean() / v ** .5)


def event_job(a):
    return event_test(_D, *a)


def market_mask(D, m):
    return D.kosdaq if m == "KOSDAQ" else ~D.kosdaq


def random_signal(D, s, m, seed):
    """신호와 같은 날, 같은 수만큼, 같은 시장에서 같은 필터를 통과하고 250일선 위에 있는 비돌파 종목."""
    p, rng, out = parts(D), np.random.default_rng(seed), np.zeros_like(s)
    with np.errstate(invalid="ignore"):
        pool = D.universe() & p["bw"] & p["day"] & p["to"] & market_mask(D, m) & ~s & (D.aclose > D.ma250)
    for t in np.flatnonzero(s.any(1)):
        c = np.flatnonzero(pool[t])
        if len(c):
            out[t, rng.choice(c, min(len(c), s[t].sum()), replace=False)] = True
    return out


def ci(r, seed=0):
    """진입 월 단위 블록 부트스트랩 95% 구간."""
    g = r.groupby(_D.dates[r.t_in].to_period("M")).ret.agg(["sum", "size"]).to_numpy()
    k = np.random.default_rng(seed).integers(0, len(g), (2000, len(g)))
    b = g[k].sum(1)
    return np.percentile(b[:, 0] / b[:, 1] * 100, [2.5, 97.5])


def job(a):
    group, label, m, per, ex, filt, slots, seeds, rnd, slip, skip = a
    D, P = _D, PERIODS[per]
    s = cached((m, *sorted(filt.items())), lambda: entry(D, **filt) & market_mask(D, m))
    if rnd is not None:
        s = cached((m, "rnd", rnd), lambda: random_signal(D, s, m, rnd))
    r = all_trades(D, s, ex, *P, slip=slip)
    eqs = [portfolio(D, s, ex, *P, slots=slots, rank="random", seed=k, slip=slip, skip=skip)[0] for k in range(seeds)]
    p = pd.DataFrame([stats(e) for e in eqs])
    lo, hi = ci(r)
    t = trade_stats(r.ret, r.days)
    o = dict(group=group, label=label, market=m, period=per, n=t["n"], win=t["win"], avg=t["avg"], ci_lo=lo, ci_hi=hi, med=t["med"], avg_win=t["avg_win"], avg_loss=t["avg_loss"],
             PF=t["PF"], days=t["days"], CAGR=p.CAGR.mean(), p10=p.CAGR.quantile(.1), p90=p.CAGR.quantile(.9), MDD=p.MDD.mean(), Sharpe=p.Sharpe.mean())
    if group == "A.최종전략" and slots == 20 and skip:
        y = pd.concat([e.resample("YE").last().pipe(lambda v: v / v.shift(1).fillna(1.0) - 1) for e in eqs], axis=1).mean(axis=1)
        o["yearly"] = {i.year: v * 100 for i, v in y.items()}
        od = np.array([D.odd[x.t_in + 1:x.t_out + 1, x.j].any() for x in r.itertuples()])
        o["odd"] = (int(od.sum()), r.ret[~od].mean() * 100)
        top = r.ret.sort_values(ascending=False)
        o["top5"] = top.iloc[int(len(top) * .05):].mean() * 100
    return o


if __name__ == "__main__":
    J = []
    for m in ("KOSPI", "KOSDAQ"):
        for per in PERIODS:
            for n, sd, sk in ((20, 1, 0), (10, 40, .3), (20, 40, .3), (30, 40, .3), (50, 20, .3)):
                J.append(("A.최종전략", f"{n}종목 {'신호30%누락' if sk else '전부'}", m, per, FINAL, {}, n, sd, None, .001, sk))
            # 비교군은 모두 20종목, 신호 30% 무작위 누락 16회
            J += [("B.필터", l, m, per, FINAL, f, 20, 16, None, .001, .3) for l, f in FILTERS.items()]
            J += [("C.매도", str(e), m, per, e, {}, 20, 16, None, .001, .3) for e in EXITS]
            J += [("D.무작위", f"#{i}", m, per, FINAL, {}, 20, 6, i, .001, .3) for i in range(8)]
            J += [("D2.250일보유", "돌파", m, per, Exit(days=250), {}, 20, 16, None, .001, .3)]
            J += [("D2.250일보유", f"무작위 #{i}", m, per, Exit(days=250), {}, 20, 6, i, .001, .3) for i in range(4)]
            J += [("E.슬리피지", f"{x:.1%}", m, per, FINAL, {}, 20, 16, None, x, .3) for x in (.002, .003, .005)]
    with ProcessPoolExecutor(12, initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, J, chunksize=1))
        ev = pd.DataFrame(ex.map(event_job, [(m, p, h) for m in ("KOSPI", "KOSDAQ") for p in PERIODS for h in (20, 60, 120)]))
    r.drop(columns=["yearly", "odd", "top5"]).to_csv("results_by_market.csv" if K == 1.39 else f"results_by_market_k{K:g}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(f"상단 밴드 {K}σ")
    print("돌파 신호의 순수 효과(같은 날 비돌파 종목 대비 %)"); print(ev.round(2).to_string(index=False))
    c = ["n", "win", "avg", "ci_lo", "ci_hi", "med", "PF", "days", "CAGR", "p10", "p90", "MDD", "Sharpe"]
    D = Data()
    for m in ("KOSPI", "KOSDAQ"):
        print(f"\n######## {m}")
        x = r[r.market == m]
        print(x[x.group != "D.무작위"].set_index(["group", "label", "period"])[c].round(2).to_string())
        print("무작위 8회 평균\n", x[x.group == "D.무작위"].groupby("period")[c].mean().round(2).to_string())
        for q in x[x.yearly.notna()].itertuples():
            print(q.period, "판별불가 이벤트 통과 거래(건수, 제외시 평균%)", q.odd, "| 상위5% 거래 제외 평균%", round(q.top5, 2))
        for per, P in PERIODS.items():
            i = D.index[m].loc[P[0]:P[1]]
            print(per, "지수", {k: round(float(v), 2) for k, v in stats(i).items()})
        yr = {}
        for q in x[x.yearly.notna()].itertuples():
            yr |= q.yearly
        e = D.index[m].resample("YE").last()
        iy = (e / e.shift(1) - 1) * 100
        iy.index = iy.index.year
        print(pd.DataFrame({"전략": pd.Series(yr), "지수": iy}).loc[2011:].T.round(1).to_string())
