"""가격 도달 매도 규칙 탐색(매수 규칙은 확정본 고정). 2011-2018에서 고르고 2019-2026으로 확인한다.

손절이 없는 규칙은 물린 종목을 계속 안고 가므로(고정 익절 표의 마지막 열에 참고로만 남김) 후보에서 뺀다."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE, TRIALS
from engine import Data
from exit_engine import Trades
from final_strategy import MAX_GAP, MAX_TURNOVER, MIN_PRICE, MIN_VALUE, signal

TP, SL = (.10, .15, .20, .30, .40, .50, .70, 1.0, 1.5, None), (.05, .07, .10, .15, .20, .25, .30, .35, .40, .50, None)
FAMILIES = {
    "고정 익절x손절": ("tp", TP, "sl", SL, {}),
    "추적x고정손절": ("trail", (.10, .15, .20, .25, .30, .35, .40), "sl", (.07, .10, .15, .20, .25, .30), {}),
    "밴드 익절x손절": ("hi", (2.5, 3., 3.5, 4., None), "lo", (1., .5, 0., -.5, -1., -1.5, -2.), {}),
    "변동성 익절x손절": ("vtp", (3, 5, 8, 12, 16, None), "vsl", (2, 3, 5, 8, 10, 12), {}),
    "이익후 추적10%x손절": ("arm", (.10, .20, .30, .50), "sl", (.10, .15, .20, .25, .30, .40), dict(trail=.10)),
    "이익후 추적20%x손절": ("arm", (.10, .20, .30, .50), "sl", (.10, .15, .20, .25, .30, .40), dict(trail=.20)),
}
SEEDS = 24
# 시장과 진입 조건: EXIT_MARKET=KOSPI, EXIT_FILTER=0(돌파만)/1(이격·회전율 조건 포함)
MARKET, FILTER = os.environ.get("EXIT_MARKET", "KOSDAQ"), os.environ.get("EXIT_FILTER", "1") == "1"
TAG = "" if (MARKET, FILTER) == ("KOSDAQ", True) else f"_{MARKET.lower()}_{'filter' if FILTER else 'raw'}"
_X = None


def entry_signal(D):
    if MARKET == "KOSDAQ" and FILTER:
        return signal(D)
    s = D.signals(k=1.65 if MARKET == "KOSDAQ" else 1.56, min_value=MIN_VALUE, min_price=MIN_PRICE) & (D.kosdaq if MARKET == "KOSDAQ" else ~D.kosdaq)
    if FILTER:
        with np.errstate(all="ignore"):
            s &= (D.aclose / D.ma250 - 1 < MAX_GAP) & (D.val20 / D.mcap < MAX_TURNOVER)
    return s


def init():
    global _X
    D = Data()
    _X = Trades(D, sig=entry_signal(D))


def configs():
    for f, (a, A, b, B, extra) in FAMILIES.items():
        for x, u in enumerate(A):
            for y, v in enumerate(B):
                if u is None and v is None:
                    continue
                yield f, x, y, {a: u, b: v, **extra}


def met(e):
    """e: 시드 x 일자 자산. 시드별로 계산해 평균한다."""
    r = e[:, 1:] / e[:, :-1] - 1
    c = (e[:, -1] / e[:, 0]) ** (245 / e.shape[1]) - 1
    d = (e / np.maximum.accumulate(e, axis=1) - 1).min(1)
    return dict(CAGR=c.mean() * 100, p10=np.quantile(c, .1) * 100, p90=np.quantile(c, .9) * 100, MDD=d.mean() * 100, worst=d.min() * 100, Sharpe=(r.mean(1) / r.std(1)).mean() * 245 ** .5)


def trade_part(ex, kr, a, b):
    k, ret = kr
    t = _X.t[k]; m = (t >= a) & (t < b)
    k, ret = k[m], ret[m]
    h = np.minimum(ex[0][k], _X.D.T - 1) - _X.i[k] + 1
    kind = ex[4][k]
    return dict(n=len(k), win=(ret > 0).mean() * 100, avg=ret.mean() * 100, med=np.median(ret) * 100, avg_win=ret[ret > 0].mean() * 100, avg_loss=ret[ret <= 0].mean() * 100, PF=ret[ret > 0].sum() / -ret[ret <= 0].sum(), days=h.mean(), med_days=np.median(h),
                over250=(h > 250).mean() * 100, tp=(kind == "익절").mean() * 100, sl=(kind == "손절").mean() * 100)


def job(a):
    f, x, y, rule, slip = a
    ex = _X.exits(**rule, slip=slip)
    e = np.stack([_X.simulate(ex, seed=k, slip=slip) for k in range(SEEDS)])
    D, s0 = _X.D, _X.D.day("2011-01-10")
    c = D.day("2019-01-01")
    o, kr = dict(family=f, x=x, y=y, rule=rule, slip=slip), _X.trade_returns(ex, slip)
    for n, i, j in (("IS", s0, c), ("OOS", c - 1, D.T), ("ALL", s0, D.T)):
        o |= {f"{n}_{k}": v for k, v in met(e[:, i - s0:j - s0]).items()} | {f"{n}_{k}": v for k, v in trade_part(ex, kr, i, j).items()}
    o["curve"] = e.astype(np.float32)
    return o


def name(r):
    return " ".join(f"{k}={v:g}" for k, v in r.items() if v is not None)


if __name__ == "__main__":
    J = [(*c, .002) for c in configs()] + [("기준: 40일 보유", 0, 0, dict(days=40), .002)]
    with ProcessPoolExecutor(int(os.environ.get("EXIT_WORKERS", 12)), initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, J, chunksize=2))
    r["name"] = r.rule.map(name)
    # 손절이 있는 규칙만 대상으로, 표에서 인접한 칸(3x3)까지 평균한 표본내 샤프로 고른다
    r["stop"] = [any(q.get(k) is not None for k in ("sl", "vsl", "lo")) for q in r.rule]
    for c, o in (("smooth", "IS_Sharpe"), ("OOS_smooth", "OOS_Sharpe")):
        r[c] = [r[r.stop & (r.family == a.family) & (abs(r.x - a.x) <= 1) & (abs(r.y - a.y) <= 1)][o].mean() if a.stop else np.nan for a in r.itertuples()]
    r.drop(columns="curve").to_pickle(CACHE / f"exit_search{TAG}.pkl")
    np.save(CACHE / f"exit_curves{TAG}.npy", np.stack(r.curve))
    r.drop(columns=["curve", "rule"]).round(4).to_csv(TRIALS / f"results_exit_search{TAG}.csv", index=False, encoding="utf-8-sig")
