"""매일 20종목과 매주 10종목의 수익 차이 분해. 인자: 작업 수 [이전 점수 폴더]. 매주 방식은 월~금 다섯 요일을 모두 계산해 평균한다."""
import _root
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_manual as M
from build_cache import CACHE

warnings.filterwarnings("ignore")


def init(folder=None):
    if folder: A.CACHE = CACHE / folder
    M.init([5, 10, 20]); S, D = A._G["S"], A._G["D"]; S.O = A._G["px"]["하루평균"]; f = np.vstack([A._G["last"][1:] / A._G["last"][:-1] - 1, np.full((1, S.C.shape[1]), np.nan)])
    A._G["x"] = f - np.nanmean(np.where(np.isfinite(A._G["R"]), f, np.nan), axis=1)[:, None]                       # 다음 날 수익률 - 유니버스 평균
    wk = np.asarray(D.dates.to_period("W").astype(str)); dow = D.dates.dayofweek.to_numpy(); A._G["wd"] = []
    for k in range(5):
        w = np.zeros(D.T, bool)
        for g in pd.Series(np.arange(D.T)).groupby(wk).indices.values(): m = g[dow[g] <= k]; w[m[-1] if len(m) else g[0]] = True
        A._G["wd"].append(w)


def job(a):
    k, n, s, gross = a; D, R, X = A._G["D"], A._G["R"], A._G["x"]; tax, com = D.tax, A.COMMISSION
    if gross: D.tax, A.COMMISSION = np.zeros(D.T), 0.
    try: e, tr, s0 = A.run(names=n, sell=s, when=None if k is None else A._G["wd"][k], seeds=12, **(dict(ticks=0, extra=0.) if gross else dict(ticks=1, extra=.001)))
    finally: D.tax, A.COMMISSION = tax, com
    b = D.day("2019-01-01") - s0; c = lambda z: ((z[:, -1] / z[:, 0]) ** (245 / (z.shape[1] - 1)) - 1).mean() * 100; r = e[:, 1:] / e[:, :-1] - 1
    q, i0, i1, j = tr[:, :4].astype(int).T; d = np.concatenate([np.arange(x, y) for x, y in zip(i0, i1)]); jj = np.repeat(j, i1 - i0); rk, x = R[d, jj], X[d, jj] * 1e4; bad = ~(rk >= .5)
    return dict(k=k, 주기="매일" if k is None else "매주", 종목=n, 매도=round(s * 100), gross=gross, 전=c(e[:, :b]), 후=c(e[:, b - 1:]), 전체=c(e), 후_MDD=M.met(e[:, b - 1:])["MDD"], 최종=np.log(e[:, -1]).mean(), 산술=r.mean(1).mean() * 24500, 변동손실=(r.mean(1) - np.log1p(r).mean(1)).mean() * 24500, 로그=np.log1p(r).mean() * 24500, 회전=len(tr) / 12 / ((e.shape[1] - 1) / 245) / n, 주당주문=2 * len(tr) / 12 / ((e.shape[1] - 1) / 245) / 52, 채움=(i1 - i0).sum() / 12 / (e.shape[1] - 1) / n * 100, 보유순위=np.nanmean(rk) * 100, 하위50보유=bad.mean() * 100, 하위50초과=np.nanmean(x[bad]), 상위50초과=np.nanmean(x[~bad]), 이탈매도=(~np.isfinite(R[np.maximum(i1 - 1, 0), j])).mean() * 100, fin=e[:, -1], curve=np.log(e).mean(0), s0=s0)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40); old = sys.argv[2] if len(sys.argv) > 2 else None
    todo = [(k, n, s, g) for g in ((False,) if old else (False, True)) for n, s in ((20, .5), (10, .5), (20, .3), (10, .3)) for k in (None, 0, 1, 2, 3, 4)]
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=init, initargs=(old,)) as ex: r = pd.DataFrame(ex.map(job, todo, chunksize=2))
    print("점수 폴더", old or "현재"); g = r.drop(columns=["fin", "curve", "k", "s0"]).groupby(["gross", "주기", "종목", "매도"], sort=False).mean(); g["최종만원"] = np.exp(g.최종) * 1000; print(g.drop(columns="최종").round(1).to_string())
    n = r[~r.gross]; g.round(3).to_csv(f"results_ml_gap{'_500won' if old else ''}.csv", encoding="utf-8-sig"); D = A.Short().D; dt = D.dates[r.s0[0] + 1:]
    p = n[n.주기 == "매주"].assign(방식=lambda z: z.종목.astype(str) + "/" + z.매도.astype(str)); print(p.pivot(index="방식", columns="k", values="전체").round(1).to_string()); print(p.pivot(index="방식", columns="k", values="후").round(1).to_string())
    base = n[(n.주기 == "매일") & (n.종목 == 20) & (n.매도 == 50)].iloc[0]; mon = pd.factorize(dt.to_period("M"))[0]; q = np.random.default_rng(0); y = lambda c: {int(a): round((np.exp(v) - 1) * 100) for a, v in pd.Series(c, index=dt).groupby(dt.year).sum().items()}
    B = np.diff(base.curve); print("매일20/50 계좌별 최종배수", np.sort(base.fin).round(1), "\n 연도별", y(B), "2022~ 누적", round((np.exp(B[dt.year >= 2022].sum()) - 1) * 100))
    for m, s in ((10, 50), (10, 30)):
        z = n[(n.주기 == "매주") & (n.종목 == m) & (n.매도 == s)]; f = np.concatenate(list(z.fin)); C = np.mean([np.diff(v) for v in z.curve], 0); x = pd.Series(B - C).groupby(mon).sum().to_numpy(); st = q.integers(0, len(x), (5000, len(x) // 3 + 1)); w = x[(st[:, :, None] + np.arange(3)) % len(x)].reshape(5000, -1)[:, :len(x)].mean(1) * 1200
        print(f"매주{m}/{s}: 최종배수 10/50/90% {np.quantile(f, [.1, .5, .9]).round(1)} 최저 {f.min():.1f} 최고 {f.max():.1f}, 매일20 중앙값보다 좋은 계좌 {(f > np.median(base.fin)).mean()*100:.0f}% | 매일20과 차이 {x.mean()*1200:.1f}%p/년 90% {np.quantile(w,.05):.1f}~{np.quantile(w,.95):.1f} 0이하 {(w<=0).mean():.3f}\n 연도별", y(C), "2022~ 누적", round((np.exp(C[dt.year >= 2022].sum()) - 1) * 100), "\n 연도별 로그차", pd.Series(B - C, index=dt).groupby(dt.year).sum().round(2).to_dict())
