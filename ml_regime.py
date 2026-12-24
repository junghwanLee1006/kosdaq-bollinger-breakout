"""국면에 따라 팩터 효과가 달라지는지, 그 차이를 미리 써먹을 수 있는지 본다. 5거래일마다 이후 20거래일 수익률로 잰다.
국면은 그날 종가까지의 자료로만 정한다. 재무 팩터는 financial-features 브랜치가 만든 cache/ml_fin/ml_X.npy에서 읽으며 2017년부터 쓴다."""
import numpy as np
import pandas as pd

import ml_account as A
from build_cache import CACHE

FACTORS = {"최근 5일 수익률": "r5", "최근 20일 수익률": "r20", "최근 120일 수익률": "r120", "52주 고점 근접": "hi250", "변동성(60일)": "sd60", "최대 일간 상승": "max20", "회전율": "turn", "시가총액": "mcap",
           "자본/시총": "eq_mcap", "영업이익/시총": "op_mcap", "영업이익/자산": "op_as"}
H, STEP = 20, 5


def regimes(S, D, U, ma=120, vol=20, lead=60):
    """이름 → 날짜별 참/거짓. 상승장: 대상 종목 평균 지수가 120일선 위. 고변동: 20일 변동성이 지난 1년 중앙값보다 큼. 대형주 주도: 최근 60일 코스피가 대상 종목 평균보다 더 오름."""
    c = pd.DataFrame(S.C).ffill().to_numpy(); r = np.zeros(D.T)
    with np.errstate(all="ignore"): r[1:] = np.nan_to_num(np.nanmean(np.where(U[:-1], c[1:] / c[:-1] - 1, np.nan), axis=1))       # 전날 대상이던 종목의 평균 수익률
    x = pd.Series(np.cumsum(np.log1p(r))); v = pd.Series(r).rolling(vol).std(); k = np.log(pd.Series(D.index["KOSPI"].ffill().to_numpy()))
    return {"상승장": (x > x.rolling(ma).mean()).to_numpy(), "고변동": (v > v.rolling(245, min_periods=120).median()).to_numpy(), "대형주 주도": ((k - k.shift(lead)) > (x - x.shift(lead))).to_numpy()}


def tstat(v, m):
    """겹치는 기간을 감안해 분기 평균으로 낸 t값."""
    q = pd.Series(v).groupby(m).mean().dropna(); return q.mean() / q.std() * len(q) ** .5


def walk(ic, keep, ts, yr, begin, g, w_only=None):
    """해마다 그 전 자료만으로 정한 팩터 비중으로 매긴 점수의 성적. 고정 비중: 전체 평균 상관, 국면별: 같은 국면이던 날들의 평균 상관."""
    res = []
    for y in range(2015, 2027):
        past = ts + H + 1 < begin[y]; w0 = np.nan_to_num(np.nanmean(ic[past], 0))
        for n in np.flatnonzero(yr == y):
            W = {} if w_only else {"고정 비중": w0}
            for k, v in g.items(): W[k] = np.nan_to_num(np.nanmean(ic[past & (v == v[n])], 0))
            if not w_only: W["세 국면 평균"] = sum(W[k] for k in g) / 3
            f, r = keep[n]; e = pd.Series(r).rank(pct=True).to_numpy(); m = max(1, round(len(r) * .01))
            for k, w in W.items(): x = f @ w; o = np.argsort(-x, kind="stable"); res.append((y, n, k, np.corrcoef(x, e)[0, 1], (r[o[:m]].mean() - r.mean()) * 100, (r[o[:m * 10]].mean() - r.mean()) * 100))
    return pd.DataFrame(res, columns=["연도", "n", "비중", "순위상관", "상위1%", "상위10%"])


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40)
    A.load([5, 10, 20]); S, D, R = A._G["S"], A._G["D"], A._G["R"]; tj = np.load(CACHE / "ml_tj.npy"); X = np.load(CACHE / "ml_fin/ml_X.npy", mmap_mode="r"); names = pd.read_csv(CACHE / "ml_fin/ml_names.csv").iloc[:, 0].tolist()
    U = np.zeros(R.shape, bool); U[tj[:, 0], tj[:, 1]] = True; G = regimes(S, D, U); cols = [names.index(c) for c in FACTORS.values()]; fin = np.array([c in ("eq_mcap", "op_mcap", "op_as") for c in FACTORS.values()])
    ts = np.arange(D.day("2012-01-02"), D.T - H - 2, STEP); ic, keep = np.full((len(ts), len(cols)), np.nan), []; model = np.full((len(ts), 3), np.nan)
    for n, t in enumerate(ts):
        a, b = np.searchsorted(tj[:, 0], [t, t + 1]); j = tj[a:b, 1]; y = S.so[t + 1 + H, j] / S.O[t + 1, j] - 1; k = np.isfinite(y) & S.can_open[t + 1, j]; f = np.nan_to_num(np.asarray(X[a:b])[k][:, cols], nan=.5) - .5; y = y[k]; z = pd.Series(y).rank(pct=True).to_numpy() - .5
        with np.errstate(all="ignore"): ic[n] = (f - f.mean(0)).T @ (z - z.mean()) / len(z) / f.std(0) / z.std()
        s = R[t, j[k]]; keep.append((f, y))
        if np.isfinite(s).all() and len(s): o = np.argsort(-s, kind="stable")[:max(1, round(len(s) * .01))]; model[n] = np.corrcoef(s, z)[0, 1], (y[o].mean() - y.mean()) * 100, y[o].mean() * 100
    dt = D.dates[ts]; yr = dt.year.to_numpy(); q = dt.to_period("Q"); ic[:, fin] = np.where((yr >= 2017)[:, None], ic[:, fin], np.nan); g = {k: v[ts] for k, v in G.items()}
    print("국면 비율 %", {k: round(v[yr >= 2013].mean() * 100) for k, v in g.items()}, "| 국면이 바뀐 횟수", {k: int(np.abs(np.diff(G[k][D.day('2013-01-02'):].astype(int))).sum()) for k in G})
    out = []
    for k, v in g.items():
        for c, n in enumerate(FACTORS):
            r = dict(국면=k, 팩터=n); half = [(yr >= 2013) & (yr < 2020), yr >= 2020] if not fin[c] else [(yr >= 2017) & (yr < 2022), yr >= 2022]; d = []
            for l, h in zip(("앞", "뒤"), half): r[f"{l} 해당"], r[f"{l} 아님"] = np.nanmean(ic[h & v, c]), np.nanmean(ic[h & ~v, c]); d.append(r[f"{l} 해당"] - r[f"{l} 아님"]); r[f"{l} 차이"] = d[-1]
            m = half[0] | half[1]; w = np.where(v, 1 / v[m].mean(), -1 / (~v[m]).mean()); r["전체 차이 t"] = tstat((ic[:, c] * w)[m], q[m]); r["방향 유지"] = "O" if d[0] * d[1] > 0 else "X"; out.append(r)
    o = pd.DataFrame(out); print("== 팩터와 이후 수익률의 순위 상관(앞: 2013~2019, 재무는 2017~2021 / 뒤: 그 이후)"); print(o.round(3).to_string(index=False)); o.round(4).to_csv("results_ml_regime.csv", index=False, encoding="utf-8-sig")
    for k, v in o.groupby("국면", sort=False): print(k, "앞·뒤 시기 차이의 상관", round(np.corrcoef(v["앞 차이"], v["뒤 차이"])[0, 1], 2), "| 방향 유지", (v["방향 유지"] == "O").sum(), "/", len(v))
    print("== 지금 모델의 국면별 성적(20거래일, 비용 전): 순위 상관, 상위 1% 초과수익 %, 상위 1% 수익률 %")
    for k, v in g.items():
        for l, h in (("2013~2021", (yr >= 2013) & (yr < 2022)), ("2022~", yr >= 2022)): print(f"{k:8s}{l}", "해당", np.nanmean(model[h & v], 0).round(2), "아님", np.nanmean(model[h & ~v], 0).round(2))
    C = ["순위상관", "상위1%", "상위10%"]; begin = {y: D.day(f"{y}-01-01") for y in range(2015, 2027)}; r = walk(ic, keep, ts, yr, begin, g); r["분기"] = q[r.n]; print("== 과거 자료로 정한 비중의 성적(그 다음 해)")
    for l, h in (("2015~2021", r.연도 < 2022), ("2022~", r.연도 >= 2022), ("전체", r.연도 > 0)):
        p = r[h].groupby("비중", sort=False)[["순위상관", "상위1%", "상위10%"]].mean(); b = r[h].groupby(["비중", "분기"], sort=False)[["순위상관", "상위1%", "상위10%"]].mean()
        for c in ("순위상관", "상위1%", "상위10%"): x = b[c].unstack(0); d = x.sub(x["고정 비중"], axis=0); p[c + " 차이t"] = d.mean() / d.std() * len(d) ** .5
        print(l); print(p.round(3).to_string())
    base = r[r.비중 == "고정 비중"][C].mean(); gap = lambda z: walk(ic, keep, ts, yr, begin, z, True).groupby("비중", sort=False)[C].mean() - base
    print("== 국면 기준을 바꿨을 때 고정 비중보다 나아진 폭"); print(pd.concat({f"추세 {a}일, 변동성 {b}일, 대형주 {c}일": gap({k: v[ts] for k, v in regimes(S, D, U, a, b, c).items()}) for a, b, c in ((60, 10, 20), (120, 20, 60), (200, 60, 120))}).round(3).to_string())
    rnd = np.random.default_rng(0); print("== 가짜 국면(날짜를 1~13년 밀어 놓음) 100개와 비교")
    for k, v in g.items(): z = gap({i: np.roll(v, int(rnd.integers(49, len(ts) - 49))) for i in range(100)}); a = gap({k: v}).iloc[0]; print(k, " | ".join(f"{c}: 실제 {a[c]:+.3f}, 가짜 평균 {z[c].mean():+.3f}, 가짜가 더 좋은 비율 {(z[c] >= a[c]).mean() * 100:.0f}%" for c in C))
    u, w = g["상승장"], g["고변동"]; print("상승장이면서 고변동", round((u & w).mean() * 100), "% | 상승장·저변동", round((u & ~w).mean() * 100), "% | 하락장·고변동", round((~u & w).mean() * 100), "% | 하락장·저변동", round((~u & ~w).mean() * 100), "%")
