"""손매매용으로 매매 횟수 줄이기: 종목 수 x 파는 기준 x 결정 주기. 비용은 호가 1단위 + 0.1%."""
import _root
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE
import ml_account as A
from exit_search import met


def init(hs):
    A.load(hs); S, D = A._G["S"], A._G["D"]; w = D.dates.to_period("W"); last = np.r_[w[1:] != w[:-1], True]          # 그 주 마지막 거래일
    num = np.cumsum(last); A._G["when"] = {"매일": None, "주1회": last, "2주1회": last & (num % 2 == 0), "4주1회": last & (num % 4 == 0)}
    A._G["px"] = {"시가": S.O, "하루평균": (S.O + S.H + S.L + S.C) / 4}


def job(a):
    f, n, s, px, kw = a; A._G["S"].O = A._G["px"][px]; e, tr, s0 = A.run(names=n, sell=s, when=A._G["when"][f], ticks=1, extra=.001, **({"seeds": 6} | kw)); D = A._G["D"]; b = D.day("2019-01-01")
    r = dict(주기=f, 종목수=n, 이탈=f"상위{100-s*100:.0f}%", 체결=px, **{k: v for k, v in kw.items() if k != "seeds"})
    for m, i, z in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
        q = met(e[:, i - s0:z - s0]); r |= {f"{m}_{k}": q[k] for k in ("CAGR", "p10", "p90", "MDD", "Sharpe")}
    h = tr[:, 2] - tr[:, 1]; S = e.shape[0]; yrs = e.shape[1] / 245; days = np.mean([len(np.unique(np.r_[tr[tr[:, 0] == q, 1], tr[tr[:, 0] == q, 2]])) for q in range(S)])
    y = pd.DataFrame(e.T, index=D.dates[s0:]).resample("YE").last(); y = (y / y.shift(1).fillna(1.0) - 1).mean(axis=1) * 100
    return r | dict(연거래=len(tr) / S / yrs, 주당주문=2 * len(tr) / S / yrs / 52, 주문하는날=days / yrs, 보유중앙=np.median(h), 승률=(tr[:, 4] > 0).mean() * 100, 후_거래당=tr[tr[:, 1] >= b, 4].mean() * 100, year={q.year: round(v) for q, v in y.items()})


def grid(hs, todo, workers):
    with ProcessPoolExecutor(workers, initializer=init, initargs=(hs,)) as ex:
        r = pd.DataFrame(ex.map(job, todo))
    r.insert(0, "모델", "+".join(map(str, hs))); return r


C = ["모델", "주기", "종목수", "이탈", "체결", "전_CAGR", "전_Sharpe", "후_CAGR", "후_p10", "후_p90", "후_MDD", "후_Sharpe", "주당주문", "주문하는날", "보유중앙", "승률", "후_거래당"]
if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_rows", 200)
    hs = [int(x) for x in sys.argv[1].split(",")]
    todo = [(f, n, s, "하루평균", {}) for f, n, s in itertools.product(("매일", "주1회", "2주1회"), (5, 10, 20), (.5, .3, .1))] + [(f, 10, s, "시가", {}) for f, s in itertools.product(("매일", "주1회", "2주1회"), (.5, .3))]
    r = grid(hs, todo, int(sys.argv[2])); r.to_pickle(CACHE / f"ml_manual_{'_'.join(map(str, hs))}.pkl"); print(r[C].round(1).to_string(index=False))
