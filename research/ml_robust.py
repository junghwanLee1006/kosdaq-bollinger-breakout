"""5일+10일 모델(순위 합산, 상위 50% 밖으로 떨어지면 매도) 점검: 호가 단위 비용, 거래대금 하한, 단순 점수, 지수 초과수익 검정."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
from build_cache import CACHE
from exit_search import met


def picks(names):
    """2013-2018에 모델 상위 2%로 뽑힌 종목의 지표 평균 순위."""
    X = np.load(CACHE / "ml_X.npy", mmap_mode="r"); tj = np.load(CACHE / "ml_tj.npy"); D, R = A._G["D"], A._G["R"]; r = R[tj[:, 0], tj[:, 1]]
    k = np.flatnonzero((tj[:, 0] < D.day("2019-01-01")) & (r > .98)); return pd.Series(np.nanmean(np.asarray(X[k]), 0), names)


def init():
    A.load([5, 10]); D = A._G["D"]; names = pd.read_csv(CACHE / "ml_names.csv").iloc[:, 0].tolist(); m = picks(names).drop("kosdaq") - .5
    top, used = [], {}                                                       # 성격이 겹치는 지표는 하나씩만
    grp = lambda n: {"on": "밤낮", "da": "밤낮", "sd": "변동성", "hl": "변동성", "ma": "변동성", "mi": "변동성", "tu": "유동성", "va": "유동성", "il": "유동성", "mc": "유동성", "vr": "거래량변화", "up": "거래량변화", "pr": "주가", "po": "종가위치"}.get(n[:2], "단기하락" if n in ("r1", "r2", "r3", "r5", "r10", "rz1", "rz5", "z20", "hi20") else "장기추세")
    for n in m.abs().sort_values(ascending=False).index:
        if grp(n) not in used and len(top) < 5: used[grp(n)] = 1; top.append(n)
    X = np.load(CACHE / "ml_X.npy", mmap_mode="r"); tj = np.load(CACHE / "ml_tj.npy"); s = sum(np.nan_to_num(np.asarray(X[:, names.index(n)]), nan=.5) * np.sign(m[n]) for n in top); M = np.full(D.aclose.shape, np.nan, np.float32); M[tj[:, 0], tj[:, 1]] = s
    A._G.update(simple=pd.DataFrame(M).rank(axis=1, pct=True).to_numpy(np.float32), top=[(n, round(m[n] + .5, 2)) for n in top], m=m)
    x = D.index.KOSDAQ.ffill(); A._G["reg"] = (x > x.rolling(60).mean()).to_numpy()


def job(a):
    name, kw = a
    if kw.pop("reg", False): kw["regime"] = A._G["reg"]
    r = A.job((name, dict(sell=.5, seeds=4) | kw))
    if name in ("1호가", "1호가+0.1%", "1호가+0.1% 10억+"):
        D = A._G["D"]; e, tr, s0 = A.run(sell=.5, seeds=4, **kw); r["curve"] = np.diff(np.log(e), axis=1).mean(0)
        i, j = tr[:, 1].astype(int), tr[:, 3].astype(int); v = D.val20[i - 1, j]; r["info"] = f"산 종목의 하루 거래대금(억) 하위10%/중앙/상위10%: {np.round(np.quantile(v, [.1, .5, .9]) / 1e8, 1)} | 시가총액 중앙 {np.median(D.mcap[i-1,j])/1e8:.0f}억 | 1호가 비율 중앙 {np.median(A._G['tick'][i,j])*100:.2f}% 평균 {A._G['tick'][i,j].mean()*100:.2f}%"
        if name == "1호가": r["top"], r["m"] = A._G["top"], A._G["m"]; r["raw"] = check(tr)
    return r


def check(tr):
    """무작위 거래 300건을 원자료 시가로 다시 계산."""
    D = A._G["D"]; q = tr[np.random.default_rng(0).choice(len(tr), 300, replace=False)]; bad = n = 0
    for _, e, x, j, r in q:
        e, x, j = int(e), int(x), int(j); f = pd.Series(D.aclose[e:x + 1, j] / D.rawclose[e:x + 1, j])
        if f.max() / f.min() - 1 > 1e-9 or not np.isfinite(D.rawopen[x, j]): continue        # 권리락이 낀 거래는 제외
        t = A._G["tick"]; y = D.rawopen[x, j] * (1 - t[x, j]) * (1 - A.COMMISSION - D.tax[x]) / (D.rawopen[e, j] * (1 + t[e, j]) * (1 + A.COMMISSION)) - 1; n += 1; bad += abs(y - r) > 1e-6
    return f"원자료 시가 재계산 불일치 {bad}/{n}"


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.unicode.east_asian_width", True)
    todo = [("1호가", dict(ticks=1)), ("1호가+0.1%", dict(ticks=1, extra=.001)), ("2호가", dict(ticks=2)), ("1호가+0.1% 10억+", dict(ticks=1, extra=.001, lo=1e9)), ("1호가+0.1% 30억+", dict(ticks=1, extra=.001, lo=3e9)), ("1호가+0.1% 100억+", dict(ticks=1, extra=.001, lo=1e10)),
            ("1호가+0.1% 10종목", dict(ticks=1, extra=.001, names=10)), ("1호가+0.1% 40종목", dict(ticks=1, extra=.001, names=40)), ("1호가+0.1% 이탈상위70%", dict(ticks=1, extra=.001, sell=.3)), ("1호가+0.1% 지수60일선위", dict(ticks=1, extra=.001, reg=True)),
            ("단순점수 1호가+0.1%", dict(ticks=1, extra=.001, score="simple")), ("단순점수 10억+", dict(ticks=1, extra=.001, score="simple", lo=1e9))]
    with ProcessPoolExecutor(8, initializer=init) as ex: r = pd.DataFrame(ex.map(job, todo))
    c = ["규칙", "전_CAGR", "전_MDD", "후_CAGR", "후_MDD", "전체_CAGR", "보유평균", "보유중앙", "연거래", "승률", "전_거래당", "후_거래당"]; r[c].round(3).to_csv("results_ml_robust.csv", index=False, encoding="utf-8-sig"); print(r[c].round(1).to_string(index=False))
    D = A.Short().D; s0, b = D.day("2013-01-10"), D.day("2019-01-01"); ret = {m: np.diff(np.log(D.index[m].ffill().to_numpy()[s0:])) for m in ("KOSPI", "KOSDAQ")}
    yr = D.dates[s0 + 1:].year; print("연도별 지수", {m: {int(y): round((np.exp(v[yr == y].sum()) - 1) * 100) for y in np.unique(yr)} for m, v in ret.items()})
    print(r.top[0]); print("뽑힌 종목의 지표 평균 순위(0.5=보통):", (r.m[0] + .5).round(2).sort_values().to_dict()); print(r.raw[0]); mon = pd.factorize(D.dates[s0 + 1:].to_period("M"))[0]
    for i in r.index[r.curve.notna()]:
        cv = r.curve[i][:len(yr)]; print("\n", r.규칙[i], r["info"][i]); print("연도별", {int(y): round((np.exp(cv[yr == y].sum()) - 1) * 100) for y in np.unique(yr)})
        for m in ret:
            for n, k in (("2013-18", yr < 2019), ("2019-26", yr >= 2019)):
                x = pd.Series((cv - ret[m])[k]).groupby(mon[k]).sum().to_numpy(); g = np.random.default_rng(0); L = 3; st = g.integers(0, len(x), (4000, len(x) // L + 1)); bs = x[(st[:, :, None] + np.arange(L)) % len(x)].reshape(4000, -1)[:, :len(x)].mean(1) * 12
                print(f"  {m} 대비 {n}: 연 초과 {x.mean()*1200:.1f}%p, 90% 구간 {np.quantile(bs,.05)*100:.1f}~{np.quantile(bs,.95)*100:.1f}, 0 이하일 확률 {(bs<=0).mean():.3f}, 이긴 해 {sum((np.exp(cv[yr==y].sum())>np.exp(ret[m][yr==y].sum())) for y in np.unique(yr[k]))}/{len(np.unique(yr[k]))}")
