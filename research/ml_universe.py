"""ML 전략의 유니버스: 조건별 탈락 수, 연도별 종목 수, 실제 매수 종목의 구성, 유니버스를 좁혔을 때의 성과(매주 10종목, 하위 50%면 매도)."""
import _root
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_weekday as W
from short_ml import MIN_PRICE, MIN_VALUE

warnings.filterwarnings("ignore")
V = {"기본(3억+)": {}, "5억+": dict(lo=5e8), "10억+": dict(lo=1e9), "50억+": dict(lo=5e9), "코스피만": dict(market="KOSPI"), "코스닥만": dict(market="KOSDAQ")}


def job(a):
    name, k = a; D = A._G["D"]; wk = np.asarray(D.dates.to_period("W").astype(str)); dow = D.dates.dayofweek.to_numpy(); w = np.zeros(D.T, bool)
    for g in pd.Series(np.arange(D.T)).groupby(wk).indices.values(): m = g[dow[g] <= k]; w[m[-1] if len(m) else g[0]] = True
    e, tr, s0 = A.run(names=10, sell=.5, when=w, ticks=1, extra=.001, seeds=6, **V[name]); b = D.day("2019-01-01") - s0; c = lambda z: ((z[:, -1] / z[:, 0]) ** (245 / (z.shape[1] - 1)) - 1).mean() * 100
    return dict(이름=name, 요일=k, 전=c(e[:, :b]), 후=c(e[:, b - 1:]), 후_MDD=W.M.met(e[:, b - 1:])["MDD"], 후2022=(np.exp(np.log(e[:, -1] / e[:, D.day("2022-01-01") - 1 - s0]).mean()) - 1) * 100, tr=tr)


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.unicode.east_asian_width", True)
    with ProcessPoolExecutor(6, initializer=W.init) as ex: r = pd.DataFrame(ex.map(job, [(n, k) for n in V for k in range(5)]))
    o = r.drop(columns="tr").groupby("이름", sort=False).mean(numeric_only=True).drop(columns="요일"); o["후최저"], o["후최고"] = r.groupby("이름").후.min(), r.groupby("이름").후.max(); print(o.round(1).to_string()); o.round(3).to_csv("results_ml_universe.csv", encoding="utf-8-sig")
    A.load([5, 10, 20]); S, D, R = A._G["S"], A._G["D"], A._G["R"]; L = np.isfinite(D.rawclose); com = np.array([t.endswith("0") for t in D.tickers]); nm = D.names.astype(str)
    U = np.isfinite(R); t = D.T - 1; c = L[t].copy(); print("\n기준일", D.dates[t].date(), "상장", c.sum(), "코스피", (c & ~D.kosdaq[t]).sum(), "코스닥", (c & D.kosdaq[t]).sum())
    sp = np.char.find(nm.astype("U"), "스팩") >= 0; tr20 = (L & ~(D.value > 0))[t - 19:t + 1].any(0)
    for n, m in (("보통주", com), ("스팩 제외", ~sp), ("상장 250일+", np.isfinite(D.sd250[t])), ("20일 정지 없음", ~tr20), (f"종가 {MIN_PRICE:,}원+", D.rawclose[t] >= MIN_PRICE), ("20일 평균 거래대금 3억+", D.val20[t] >= MIN_VALUE)): c2 = c & m; print(f"  {n}: {c.sum()} -> {c2.sum()} (-{c.sum()-c2.sum()})"); c = c2
    print("  실제 모델 유니버스", U[t].sum(), "코스피", (U[t] & ~D.kosdaq[t]).sum(), "코스닥", (U[t] & D.kosdaq[t]).sum(), "| eligible 기준", (D.universe(MIN_VALUE, MIN_PRICE)[t] & S.trade[t]).sum())
    s0 = D.day("2013-01-10"); n = U[s0:].sum(1); q = (U & ~D.kosdaq)[s0:].sum(1); print("연평균 종목 수", {int(y): (int(a), int(b)) for (y, a), b in zip(pd.Series(n).groupby(D.dates[s0:].year.to_numpy()).mean().items(), pd.Series(q).groupby(D.dates[s0:].year.to_numpy()).mean())}, "(전체, 코스피)")
    z = U[t]; print("기준일 시총 억 10/25/50/75/90%", (np.quantile(D.mcap[t][z], [.1, .25, .5, .75, .9]) / 1e8).round(0), "거래대금 억", (np.quantile(D.val20[t][z], [.1, .25, .5, .75, .9]) / 1e8).round(1)); print("상장 시총 중 유니버스 비중", (np.nansum(D.mcap[t][z]) / np.nansum(D.mcap[t]) * 100).round(1))
    B = np.vstack(r[r.이름 == "기본(3억+)"].tr.to_list()); i, j = B[:, 1].astype(int) - 1, B[:, 3].astype(int); rk = lambda x: pd.DataFrame(np.where(U, x, np.nan)).rank(axis=1, pct=True).to_numpy()
    for lab, m in (("전체", i >= 0), ("2024~", D.dates[i] >= "2024-01-01")): print("매수 종목", lab, m.sum(), "코스닥 비중", round(D.kosdaq[i[m], j[m]].mean() * 100), "% 시총 억 25/50/75", (np.quantile(D.mcap[i[m], j[m]], [.25, .5, .75]) / 1e8).round(0), "거래대금 억", (np.quantile(D.val20[i[m], j[m]], [.25, .5, .75]) / 1e8).round(1), "종가", np.quantile(D.rawclose[i[m], j[m]], [.25, .5, .75]).round(0), "10억 미만", round((D.val20[i[m], j[m]] < 1e9).mean() * 100), "% 시총 1조+", round((D.mcap[i[m], j[m]] >= 1e12).mean() * 100, 1), "%")
    print("서로 다른 종목 수", len(np.unique(j)))
    from short_lib import lag
    C = S.C; rt = C / lag(C, 1) - 1; F = {"5일수익률": C / lag(C, 5) - 1, "20일수익률": C / lag(C, 20) - 1, "120일수익률": C / lag(C, 120) - 1, "20일변동성": pd.DataFrame(rt).rolling(20).std().to_numpy(), "시총": D.mcap, "거래대금": D.val20, "회전율": D.val20 / D.mcap, "250일선위치": (C - D.ma250) / D.sd250}
    print("매수 종목의 유니버스 내 백분위 중앙값(50=보통)", {k: round(float(np.nanmedian(rk(x)[i, j])) * 100) for k, x in F.items()})
    x = pd.Series(nm)[z]; print("리츠·인프라 이름", int(x.str.contains("리츠|인프라").sum()), "9로 시작하는 해외기업", int(sum(D.tickers[k].startswith("9") for k in np.flatnonzero(z))))
