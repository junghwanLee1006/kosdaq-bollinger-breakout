"""확정 매수 신호(코스닥)를 얼마나 짧게 끊어도 되는지: 보유일 상한 x 익절 x 손절. 선택은 2011-2018, 확인은 2019-2026."""
import _root
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import exit_search as xs

DAYS, TP, SL = (3, 5, 10, 15, 20, 30, None), (.05, .07, .10, .15, .20, None), (.07, .10, .20, .30, None)


def job(a):
    d, tp, sl, slip = a
    X, D = xs._X, xs._X.D
    ex = X.exits(days=d, tp=tp, sl=sl, slip=slip)
    e = np.stack([X.simulate(ex, seed=k, slip=slip) for k in range(12)])
    s0, b = D.day("2011-01-10"), D.day("2019-01-01")
    r = dict(보유상한=d or 0, 익절=tp or 0, 손절=sl or 0, 슬리피지=slip)
    for n, i, j in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
        q = xs.met(e[:, i - s0:j - s0]); r |= {f"{n}_{k}": q[k] for k in ("CAGR", "MDD", "Sharpe")}
    k, ret = X.trade_returns(ex); h = np.minimum(ex[0][k], D.T - 1) - X.i[k] + 1; post = X.t[k] >= b
    return r | dict(거래=len(k), 승률=(ret > 0).mean() * 100, 전_평균=ret[~post].mean() * 100, 후_평균=ret[post].mean() * 100, 보유평균=h.mean(), 보유중앙=np.median(h))


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40)
    todo = [(d, t, s, .002) for d, t, s in itertools.product(DAYS, TP, SL) if d or (t and s)]
    todo += [(d, t, s, .005) for d, t, s in itertools.product((5, 10, 20, None), (.10, .15, None), (.20, .30, None)) if d or (t and s)]
    with ProcessPoolExecutor(8, initializer=xs.init) as ex:
        r = pd.DataFrame(ex.map(job, todo))
    r.round(3).to_csv(f"results_short_exit{xs.TAG}.csv", index=False, encoding="utf-8-sig")
    q = r[r.슬리피지 == .002]
    print("보유상한별 표본내(전) 샤프 최고"); print(q.loc[q.groupby("보유상한").전_Sharpe.idxmax()].round(2).to_string(index=False))
    print("보유상한별 전체 평균"); print(q.groupby("보유상한")[["전_CAGR", "후_CAGR", "전체_CAGR", "전체_MDD", "보유평균"]].agg(["mean", "max"]).round(1).to_string())
    for c in ("전_CAGR", "후_CAGR"):
        print(c, "손절30% 행=보유상한 열=익절"); print(q[q.손절 == .3].pivot(index="보유상한", columns="익절", values=c).round(1).to_string())
    print("슬리피지0.5%"); print(r[r.슬리피지 == .005][["보유상한", "익절", "손절", "전_CAGR", "후_CAGR", "전체_CAGR", "전체_MDD"]].round(1).to_string(index=False))
