"""익절로 끝난 거래와 손절로 끝난 거래 비교(코스닥 확정 신호). 사용: python research/tp_sl_compare.py 익절 손절 (예: .10 .30)

2011-2018에서 차이를 찾고 2019-2026에서 유지되는지 본다. 시장 상황의 영향을 빼기 위해 종목 지표는 같은 달 거래 안의 순위로도 비교한다."""
import _root
import sys

import numpy as np
import pandas as pd

import exit_search as xs
from build_cache import CACHE

MARKET_F = ["지수20일수익률", "지수60일수익률", "지수120일선이격", "지수250일선이격", "지수20일변동성", "시장폭(250일선위비율)", "시장폭20일변화", "신호비율(5일)"]
SKIP = {"t", "j", "buyable", "ret20", "ret60", "ret120", "max60", "min60", "c3", "c5", "c10", "c20", "control", "kq", "date", "market", "재무있음"}


def trades(tp, sl):
    xs.init(); X, D = xs._X, xs._X.D
    ex = X.exits(tp=tp, sl=sl); k, ret = X.trade_returns(ex)
    d = pd.DataFrame(dict(t=X.t[k], j=X.j[k], i=X.i[k], out=ex[0][k], ret=ret, kind=ex[4][k]))
    f = pd.read_parquet(CACHE / "signals.parquet").drop_duplicates(["t", "j"])
    d = d.merge(f, on=["t", "j"], how="left", validate="1:1")
    d["loss"] = np.where(d.kind == "익절", 0., np.where(d.kind.isin(["손절", "상장폐지"]), 1., np.nan))
    d["month"] = D.dates[d.t].to_period("M").astype(str); d["post"] = D.dates[d.t] >= "2019-01-01"; d["ticker"], d["name"] = D.tickers[d.j], D.names[d.j]
    return X, D, d


def auc(x, y):
    k = np.isfinite(x) & np.isfinite(y); r = pd.Series(x[k]).rank().to_numpy(); y = y[k]; n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def within(x, y, m):
    """같은 달 안에서 (손절-익절) 순위 차이와 월 군집 t값. 0.05면 손절 종목의 순위가 평균 5%p 높다."""
    q = pd.DataFrame(dict(x=x, y=y, m=m)).dropna()
    q["x"] = q.groupby("m").x.rank(pct=True)
    a, b = q.x - q.groupby("m").x.transform("mean"), q.y - q.groupby("m").y.transform("mean")
    be = (a * b).sum() / (b * b).sum(); u = (b * (a - be * b)).groupby(q.m).sum()
    return be, be / ((u ** 2).sum() ** .5 / (b * b).sum())


def main(tp, sl):
    pd.set_option("display.width", 230); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_rows", 200)
    X, D, d = trades(tp, sl)
    r = d[d.loss.notna()].reset_index(drop=True); y = r.loss.to_numpy(); m = r.month.to_numpy(); post = r.post.to_numpy()
    print(f"### 익절 {tp:.0%} 손절 {sl:.0%}: 거래 {len(d)}, 끝난 거래 {len(r)}, 특징 결합 누락 {int(d.주가.isna().sum())}")
    print("손절률: 전반 %.1f%% 후반 %.1f%% | 방향성 없는 무작위 움직임의 이론값 %.1f%%" % (y[~post].mean() * 100, y[post].mean() * 100, tp / (tp + sl) * 100))
    feats = [c for c in r.columns if c not in SKIP | {"i", "out", "ret", "kind", "loss", "month", "post", "ticker", "name"} and pd.api.types.is_numeric_dtype(r[c])]
    rows = []
    for c in feats:
        x = r[c].to_numpy(float); o = dict(지표=c, 익절_중앙=np.nanmedian(x[y == 0]), 손절_중앙=np.nanmedian(x[y == 1]), 전_AUC=auc(x[~post], y[~post]), 후_AUC=auc(x[post], y[post]))
        if c not in MARKET_F:
            for n, k in (("전", ~post), ("후", post)):
                if np.isfinite(x[k]).sum() > 500:
                    o[f"{n}_순위차"], o[f"{n}_t"] = within(x[k], y[k], m[k])
        rows.append(o)
    T = pd.DataFrame(rows)
    T["일관"] = np.where((np.sign(T.전_순위차) == np.sign(T.후_순위차)) & (T.전_t.abs() > 2) & (T.후_t.abs() > 2), "O", "")
    T = T.sort_values("전_t", key=abs, ascending=False)
    T.round(4).to_csv(f"results_tp_sl_{round(tp*100)}_{round(sl*100)}.csv", index=False, encoding="utf-8-sig")
    print(T.round(3).to_string(index=False)); print("같은 달 비교 지표 수", int(T.전_t.notna().sum()), "전반 |t|>2:", int((T.전_t.abs() > 2).sum()), "둘 다 유지:", int((T.일관 == "O").sum()))
    r.to_pickle(CACHE / f"tp_sl_{round(tp*100)}.pkl")
    # 시기 쏠림
    g = r.groupby("month").loss.agg(["mean", "count"]); g = g[g["count"] >= 10]
    exp = (r.loss.mean() * (1 - r.loss.mean()) / g["count"]).mean()
    print("\n[시기] 월별 손절률 10~90%%: %.0f~%.0f%%, 월별 분산/우연 기대 분산 %.1f배" % (g["mean"].quantile(.1) * 100, g["mean"].quantile(.9) * 100, g["mean"].var() / exp))
    print("손절률 높은 달", g.sort_values("mean", ascending=False).head(8).round(2).to_dict("index"))
    ix = D.index.KOSDAQ.ffill().to_numpy(); e = np.minimum(r.i + 20, D.T - 1); r["지수_매수후20일"] = ix[e] / ix[r.t] - 1; r["지수_보유중"] = ix[np.minimum(r.out, D.T - 1)] / ix[r.t] - 1
    for n, k in (("전반", ~post), ("후반", post)):
        q = r[k]; print(n, "매수 후 지수(중앙): 익절", (q[q.loss == 0][["지수_매수후20일", "지수_보유중"]].median() * 100).round(1).tolist(), "손절", (q[q.loss == 1][["지수_매수후20일", "지수_보유중"]].median() * 100).round(1).tolist(),
                              "| 매수 후 20일 지수 구간별 손절률", (q.groupby(pd.cut(q["지수_매수후20일"], [-1, -.1, -.05, 0, .05, 1]), observed=True).loss.mean() * 100).round(0).tolist())
    # 같은 종목 반복
    r = r.sort_values(["j", "t"]); p = r.groupby("j"); r["prev"], r["prev_out"] = p.loss.shift(), p.out.shift(); q = r[r.prev.notna() & (r.prev_out <= r.t)]
    dm = q.loss - r.groupby("month").loss.transform("mean").reindex(q.index)
    for n, k in (("전반", ~q.post), ("후반", q.post)):
        print(f"\n[반복] {n}: 직전 거래 익절 → 이번 손절률 {q[k & (q.prev==0)].loss.mean()*100:.1f}% (n {int((k&(q.prev==0)).sum())}), 직전 손절 → {q[k & (q.prev==1)].loss.mean()*100:.1f}% (n {int((k&(q.prev==1)).sum())}), 같은 달 평균 대비 차이 {(dm[k&(q.prev==1)].mean()-dm[k&(q.prev==0)].mean())*100:.1f}%p", end="")
    w = r.groupby("j").loss.agg(["sum", "count"]); mu = r.groupby("month").loss.transform("mean"); v = (r.assign(e=r.loss - mu, b=mu * (1 - mu)).groupby("j")[["e", "b"]].sum()); v = v[w["count"] >= 5]
    print(f"\n종목별 손절 쏠림: 5회 이상 거래 {len(v)}종목, (실제-예상)² / 우연 기대 = {(v.e**2).sum()/v.b.sum():.2f} (1이면 우연)")
    # 매수 후 경로
    print("\n[매수 후 경로] n일 뒤에도 안 끝난 거래의 수익률 구간별 최종 손절률(괄호: 무작위 이론값)")
    C, e0 = D.aclose, X.D.aopen
    for h in (5, 10, 20):
        o = r[(r.out > r.i + h) & (r.i + h < D.T)]; pr = C[o.i + h - 1, o.j] / e0[o.i, o.j] - 1; b = pd.cut(pr, [-sl, -.2, -.1, -.05, 0, .05, tp]); res = []
        for z, s in o.groupby(b, observed=True):
            z0 = pr[np.isin(o.index, s.index)]
            res.append(f"{z}: 전 {s[~s.post].loss.mean()*100:.0f} 후 {s[s.post].loss.mean()*100:.0f} ({(tp-np.nanmean(z0))/(tp+sl)*100:.0f}) n{len(s)}")
        print(h, "일 |", " | ".join(res))


if __name__ == "__main__":
    main(float(sys.argv[1]), float(sys.argv[2]))
