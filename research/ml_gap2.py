"""차이 분석 보충: 비용을 올렸을 때, 유니버스 이탈 매도의 이유와 그 뒤 수익, 이탈해도 바로 팔지 않는 변형."""
import _root
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_gap as G
from short_ml import MIN_PRICE, MIN_VALUE

warnings.filterwarnings("ignore")
B = {"매일20/50": (20, .5, False), "매주10/50": (10, .5, True), "매주10/30": (10, .3, True)}
COST = {"기본(1호가+0.1%)": (1, .001), "왕복 +0.2%p": (1, .002), "왕복 +0.4%p": (1, .003), "2호가+0.1%": (2, .001)}


def init():
    G.init(); R, D = A._G["R"], A._G["D"]
    for n in (5, 20):                                                       # 이탈 뒤 n거래일까지는 마지막 순위를 유지(새로 사지는 않음)
        A._G[f"hold{n}"] = np.where(np.isfinite(R), R, np.minimum(pd.DataFrame(R).ffill(limit=n).to_numpy(), .89)).astype(np.float32)


def job(a):
    b, c, k, score = a; n, s, wk = B[b]; D, R = A._G["D"], A._G["R"]; ticks, extra = COST[c]
    e, tr, s0 = A.run(names=n, sell=s, when=A._G["wd"][k] if wk else None, seeds=8, ticks=ticks, extra=extra, score=score); y = D.day("2019-01-01") - s0; g = lambda z: ((z[:, -1] / z[:, 0]) ** (245 / (z.shape[1] - 1)) - 1).mean() * 100
    r = dict(방식=b, 비용=c, 이탈=score or "바로 매도", 전=g(e[:, :y]), 후=g(e[:, y - 1:]), 전체=g(e))
    if score is None and c.startswith("기본"):
        t, i, j = tr[:, 2].astype(int) - 1, tr[:, 2].astype(int), tr[:, 3].astype(int); out = ~np.isfinite(R[t, j]); L = A._G["last"]; T = D.T - 1; lst = np.isfinite(D.rawclose[i, j]); v, p = D.val20[t, j] < MIN_VALUE, D.rawclose[t, j] < MIN_PRICE
        f = lambda m, h: np.nanmean((L[np.minimum(i + h, T), j] / L[i, j] - 1)[m]) * 100; ew = np.cumsum(np.nan_to_num(np.nanmean(np.where(np.isfinite(R), np.vstack([L[1:] / L[:-1] - 1, np.full((1, L.shape[1]), np.nan)]), np.nan), axis=1))); mk = lambda m, h: (ew[np.minimum(i + h, T) - 1] - ew[i - 1])[m].mean() * 100
        r |= dict(순위하락=(~out).mean() * 100, 거래대금=(out & lst & v).mean() * 100, 가격만=(out & lst & ~v & p).mean() * 100, 가격전체=(out & lst & p).mean() * 100, 상폐=(out & ~lst).mean() * 100, 기타=(out & lst & ~v & ~p).mean() * 100, 이탈후20일초과=f(out & lst, 20) - mk(out & lst, 20), 순위매도후20일초과=f(~out, 20) - mk(~out, 20))
    return r


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40)
    ks = lambda b: range(5) if B[b][2] else (0,)
    todo = [(b, c, k, None) for b in B for c in COST for k in ks(b)] + [(b, "기본(1호가+0.1%)", k, h) for b in B for h in ("hold5", "hold20") for k in ks(b)]
    with ProcessPoolExecutor(5, initializer=init) as ex: r = pd.DataFrame(ex.map(job, todo, chunksize=2))
    o = r.groupby(["이탈", "비용", "방식"], sort=False).mean(numeric_only=True); print(o.round(1).to_string()); o.round(3).to_csv("results_ml_gap_cost.csv", encoding="utf-8-sig")
