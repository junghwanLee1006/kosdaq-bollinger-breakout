"""매도 규칙 후보의 강건성 점검: 비용, 종가 확인 후 다음 날 시가 체결, 종목 수, 연도별 성과, 손절 시 실제 손실."""
import _root
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import exit_search as xs

CAND = {"40일 보유": dict(days=40), "+20/-10": dict(tp=.2, sl=.1), "+20/-20": dict(tp=.2, sl=.2), "+20/-25": dict(tp=.2, sl=.25), "+20/-30": dict(tp=.2, sl=.3), "+15/-30": dict(tp=.15, sl=.3),
        "+70/-25": dict(tp=.7, sl=.25), "+20/-50": dict(tp=.2, sl=.5)}
if xs.MARKET == "KOSPI":
    CAND = {"40일 보유": dict(days=40), "+20/-30": dict(tp=.2, sl=.3), "+30/-20": dict(tp=.3, sl=.2), "+40/-30": dict(tp=.4, sl=.3), "+70/-35": dict(tp=.7, sl=.35), "+100/-30": dict(tp=1.0, sl=.3), "+100/-35": dict(tp=1.0, sl=.35),
            "+100/-50": dict(tp=1.0, sl=.5), "+30후 추적20/-30": dict(arm=.3, trail=.2, sl=.3)}
VAR = {"기본": {}, "슬리피지0.5%": dict(slip=.005), "종가확인후시가": dict(mode="close"), "10종목": dict(slots=10), "30종목": dict(slots=30)}
if os.environ.get("EXIT_BASE_ONLY"):
    VAR = {"기본": {}}
SEEDS = 24
# EXIT_CONTROL=n: 신호 대신, 같은 날 같은 조건에서 돌파하지 않은 종목을 같은 수만큼 무작위로 산 대조군
CONTROL = os.environ.get("EXIT_CONTROL")
TAG = xs.TAG + (f"_control{CONTROL}" if CONTROL else "")


def control_signal(D, seed):
    s = xs.entry_signal(D)
    pool = D.universe(min_value=xs.MIN_VALUE, min_price=xs.MIN_PRICE) & np.isfinite(D.ma250) & ~s & (D.kosdaq if xs.MARKET == "KOSDAQ" else ~D.kosdaq)
    if xs.FILTER:
        with np.errstate(all="ignore"):
            pool &= (D.aclose / D.ma250 - 1 < xs.MAX_GAP) & (D.val20 / D.mcap < xs.MAX_TURNOVER)
    g, out = np.random.default_rng(seed), np.zeros_like(s)
    for t in np.flatnonzero(s.any(1)):
        c = np.flatnonzero(pool[t])
        out[t, g.choice(c, min(len(c), s[t].sum()), replace=False)] = True
    return out


def init():
    D = xs.Data()
    xs._X = xs.Trades(D, sig=control_signal(D, int(CONTROL)) if CONTROL else xs.entry_signal(D))


def job(a):
    c, v = a
    X, D, o = xs._X, xs._X.D, VAR[v]
    slip = o.get("slip", .002)
    ex = X.exits(**CAND[c], slip=slip, mode=o.get("mode", "touch"))
    e = np.stack([X.simulate(ex, seed=k, slip=slip, slots=o.get("slots", 20)) for k in range(SEEDS)])
    s0, b = D.day("2011-01-10"), D.day("2019-01-01")
    r = dict(규칙=c, 조건=v)
    for n, i, j in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
        m = xs.met(e[:, i - s0:j - s0])
        r |= {f"{n}_{k}": m[k] for k in ("CAGR", "p10", "p90", "MDD", "worst", "Sharpe")}
    if v == "기본":
        k, ret = X.trade_returns(ex)
        kind, h = ex[4][k], np.minimum(ex[0][k], D.T - 1) - X.i[k] + 1
        lo, hi = ret[kind == "손절"], ret[kind == "익절"]
        t = dict(거래=len(k), 승률=(ret > 0).mean() * 100, 평균=ret.mean() * 100, 익절비율=(kind == "익절").mean() * 100, 손절비율=(kind == "손절").mean() * 100, 상폐=(kind == "상장폐지").sum(), 보유중=(kind == "보유중").sum(),
                 손절평균=lo.mean() * 100 if len(lo) else np.nan, 손절최악=lo.min() * 100 if len(lo) else np.nan, 익절평균=hi.mean() * 100 if len(hi) else np.nan, 보유중앙=np.median(h), 보유90=np.quantile(h, .9), 일년초과=(h > 250).mean() * 100)
        y = pd.DataFrame(e.T, index=D.dates[s0:]).resample("YE").last()
        y = (y / y.shift(1).fillna(1.0) - 1).mean(axis=1) * 100
        r |= dict(trade=t, year={q.year: x for q, x in y.items()})
    return r


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
    with ProcessPoolExecutor(int(os.environ.get("EXIT_WORKERS", 12)), initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, [(c, v) for c in CAND for v in VAR]))
    b = r[r.조건 == "기본"].set_index("규칙")
    print(b.drop(columns=["조건", "trade", "year"]).round(2).to_string())
    print(pd.DataFrame(b.trade.to_dict()).T.round(1).to_string())
    print(pd.DataFrame(b.year.to_dict()).T.round(1).to_string())
    print(r.pivot(index="규칙", columns="조건", values=["전_CAGR", "후_CAGR", "전체_MDD"]).loc[list(CAND)].round(1).to_string())
    r.drop(columns=["trade", "year"]).round(3).to_csv(f"results_exit_stress{TAG}.csv", index=False, encoding="utf-8-sig")
