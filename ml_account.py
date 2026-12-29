"""모델 점수로 운용하는 계좌. 매일 종가 뒤 점수를 보고 다음 날 시가에 매매한다. 점수 순위가 sell 아래로 떨어지거나 보유일이 days에 이르면 판다.
한 종목은 20일 평균 거래대금의 CAP배까지만 산다. 한도 때문에 남은 돈은 현금으로 둔다. 시작 자금(MONEY, 원)이 클수록 한도에 더 자주 걸린다."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE, TRIALS
from engine import COMMISSION
from exit_search import met
from short_lib import Short

CAP, MONEY = .001, 1e7                                  # 매수 한도 0.1%(2026-12-22 결정), 시작 자금 1,000만원
_G = {}


def ranks(scores, tj, shape):
    """예측 기간별 점수를 같은 날 종목끼리의 순위로 바꿔 더하고, 그 합의 순위를 다시 매긴다(1 = 가장 좋음)."""
    R = 0
    for p in scores:
        M = np.full(shape, np.nan, np.float32); M[tj[:, 0], tj[:, 1]] = p; R = R + pd.DataFrame(M).rank(axis=1, pct=True).to_numpy(np.float32)
    return pd.DataFrame(R).rank(axis=1, pct=True).to_numpy(np.float32)


def load(hs):
    S = Short(); D = S.D
    with np.errstate(all="ignore"):
        ok = S.trade & ~D.pend & ~((D.ahigh == D.alow) & (D.rawopen <= D.base * (1 - D.lim + .005)[:, None]))
    _G.update(S=S, D=D, ok=ok, tick=tick_ratio(D), R=ranks([np.load(CACHE / f"ml_score_{h}.npy") for h in hs], np.load(CACHE / "ml_tj.npy"), S.C.shape), last=pd.DataFrame(S.C).ffill().to_numpy())


def tick_ratio(D):
    """시가 기준 호가 1단위의 비율. 2023-01-25 호가 단위 개편을 반영한다."""
    p = np.asarray(D.rawopen); new = (D.dates >= "2023-01-25")[:, None]
    with np.errstate(all="ignore"):
        old = np.select([p < 1000, p < 5000, p < 10000, p < 50000, p < 100000, p < 500000], [1, 5, 10, 50, 100, 500], 1000); old = np.where(D.kosdaq & (p >= 50000), 100, old)
        nw = np.select([p < 2000, p < 5000, p < 20000, p < 50000, p < 200000, p < 500000], [1, 5, 10, 50, 100, 500], 1000)
        return np.where(np.isfinite(p), np.where(new, nw, old) / p, 0.)


def run(names=20, sell=.8, days=None, lo=0, hi=1e15, slip=.002, seeds=8, skip=.3, market=None, start="2013-01-10", regime=None, ticks=None, extra=0., score=None, when=None, cap=CAP, money=MONEY):
    """반환: 계좌별 일일 잔고(시작 = 1), 거래(계좌, 매수일, 매도일, 종목, 수익률, 매수액 = 시작 자금 대비), 시작일. 일별 현금은 _G["cash"]에 둔다."""
    S, D, ok, R = _G["S"], _G["D"], _G["ok"], _G["R"]; O, C, last = S.O, S.C, _G["last"]; s0 = D.day(start); eqs, cashes, trades = [], [], []
    R = R if score is None else _G[score]; SL = np.full(S.O.shape, slip) if ticks is None else ticks * _G["tick"] + extra
    with np.errstate(all="ignore"):
        U = np.isfinite(R) & (R > .9) & (D.val20 >= lo) & (D.val20 < hi)
        if market: U &= D.kosdaq if market == "KOSDAQ" else ~D.kosdaq
    order = [np.flatnonzero(U[t])[np.argsort(-R[t, U[t]])] if U[t].any() else np.array([], int) for t in range(D.T)]
    for q in range(seeds):
        g = np.random.default_rng(q); cash, pos, eq, left = 1., {}, [1.], [1.]
        for t in range(s0, D.T - 1):
            i = t + 1; val = eq[-1]; out = set()
            for j in list(pos):
                n, e, c = pos[j]
                if not np.isfinite(C[i, j]):
                    cash += n * last[i, j] * (1 - .01) * (1 - COMMISSION - D.tax[i]); trades.append((q, e, i, j, n * last[i, j] * (1 - .01) * (1 - COMMISSION - D.tax[i]) / c - 1, c)); del pos[j]; continue
                if when is not None and not when[t]: continue                 # 매매를 결정하는 날이 아니면 그대로 둔다
                r = R[t, j]
                if ok[i, j] and ((np.isfinite(r) and r < sell) or not np.isfinite(r) or (days and i - e >= days)):
                    if days and i - e >= days and np.isfinite(r) and r >= max(sell, .98):       # 여전히 최상위면 계속 보유
                        continue
                    x = n * O[i, j] * (1 - SL[i, j]) * (1 - COMMISSION - D.tax[i]); cash += x; trades.append((q, e, i, j, x / c - 1, c)); out.add(j); del pos[j]
            free = names - len(pos)
            if free > 0 and (regime is None or regime[t]) and (when is None or when[t]):
                a = val / names
                for j in order[t]:
                    if free <= 0 or cash < a * .2: break
                    if j in pos or j in out or (skip and g.random() < skip): continue
                    if S.can_open[i, j]:
                        c = min(a, cash, cap * D.val20[t, j] / money) if cap else min(a, cash); pos[j] = (c / (O[i, j] * (1 + SL[i, j]) * (1 + COMMISSION)), i, c); cash -= c
                    free -= 1
            eq.append(cash + sum(n * C[i, j] for j, (n, e, c) in pos.items())); left.append(cash)
        eqs.append(eq); cashes.append(left)
    _G["cash"] = np.array(cashes)
    return np.array(eqs), np.array(trades), s0


def job(a):
    name, kw = a; e, tr, s0 = run(**kw); D = _G["D"]; b = D.day("2019-01-01"); r = dict(규칙=name)
    for n, i, z in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
        q = met(e[:, i - s0:z - s0]); r |= {f"{n}_{k}": q[k] for k in ("CAGR", "MDD", "Sharpe")}
    h = tr[:, 2] - tr[:, 1]; post = tr[:, 1] >= b
    y = pd.DataFrame(e.T, index=D.dates[s0:]).resample("YE").last(); y = (y / y.shift(1).fillna(1.0) - 1).mean(axis=1) * 100
    return r | dict(보유평균=h.mean(), 보유중앙=np.median(h), 연거래=len(tr) / e.shape[0] / (e.shape[1] / 245), 승률=(tr[:, 4] > 0).mean() * 100, 전_거래당=tr[~post, 4].mean() * 100, 후_거래당=tr[post, 4].mean() * 100, year={q.year: round(v) for q, v in y.items()})


def init(hs):
    load(hs)


if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 30)
    hs = [int(x) for x in sys.argv[1].split(",")]
    todo = [(f"5일마다 교체 sell0", dict(sell=0, days=5)), ("10일 교체", dict(sell=0, days=10))] + [(f"상위{100-s*100:.0f}% 이탈 시", dict(sell=s)) for s in (.95, .9, .8, .7, .6, .5)] + [(f"상위{100-s*100:.0f}%·최대10일", dict(sell=s, days=10)) for s in (.8, .6)]
    todo += [("상위30% 10억+", dict(sell=.7, lo=1e9)), ("상위30% 50억+", dict(sell=.7, lo=5e9)), ("상위30% 16.5억-", dict(sell=.7, hi=1.65e9)), ("상위30% 코스피", dict(sell=.7, market="KOSPI")), ("상위30% 코스닥", dict(sell=.7, market="KOSDAQ")), ("상위30% 슬립0.5%", dict(sell=.7, slip=.005)), ("상위30% 40종목", dict(sell=.7, names=40))]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 8, initializer=init, initargs=(hs,)) as ex:
        r = pd.DataFrame(ex.map(job, todo))
    r.drop(columns="year").round(3).to_csv(TRIALS / f"results_ml_{'_'.join(map(str, hs))}.csv", index=False, encoding="utf-8-sig"); print("모델", hs); print(r.drop(columns="year").round(2).to_string(index=False)); print(r.year[4])
    D = Short().D
    for m in ("KOSPI", "KOSDAQ"):
        x = D.index[m].ffill(); print(m, {n: round(((x.iloc[z - 1] / x.iloc[i]) ** (245 / (z - i)) - 1) * 100, 1) for n, i, z in (("2013-18", D.day("2013-01-10"), D.day("2019-01-01")), ("2019-26", D.day("2019-01-01") - 1, D.T), ("전체", D.day("2013-01-10"), D.T))})
