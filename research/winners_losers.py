"""수익 종목과 손해 종목의 특징 비교(60거래일 보유 기준). 발견 구간과 검증 구간을 나눠 같은 방향인지 본다."""
import _root
import numpy as np
import pandas as pd

from build_cache import CACHE

STOCK = ["당일상승률", "5일수익률", "20일수익률", "60일수익률", "120일수익률", "250일수익률", "20일선이격", "250일선이격", "250일선기울기", "52주고점대비", "52주저점대비",
         "밴드폭(σ/250일선)", "20일변동성", "120일변동성", "20일최대일간상승", "직전돌파후경과일", "종가위치(고저)", "시가갭", "당일거래대금/20일", "거래대금20일/120일",
         "회전율(20일)", "당일회전율", "거래대금(20일)", "시가총액", "주가", "상장후경과일", "상대강도20일", "상대강도60일", "상대강도250일"]
FIN = ["순이익/시총", "영업이익/시총", "자본/시총", "매출/시총", "영업이익률", "ROE", "매출성장", "영업익성장", "부채비율"]
MKT = ["지수20일수익률", "지수60일수익률", "지수120일선이격", "지수250일선이격", "지수20일변동성", "시장폭(250일선위비율)", "시장폭20일변화", "신호비율(5일)"]


def load(gap=20, file="signals.parquet"):
    """같은 종목의 신호가 gap거래일 안에 반복되면 첫 번째만 쓴다."""
    d = pd.read_parquet(CACHE / file)
    d = d[d.buyable & d.ret60.notna() & (d.date >= "2011-01-10")].sort_values(["j", "t"])
    keep, last = np.zeros(len(d), bool), {}
    for n, (j, t) in enumerate(zip(d.j, d.t)):
        if t - last.get(j, -999) >= gap:
            keep[n], last[j] = True, t
    return d[keep].reset_index(drop=True)


def nw(x, lag=3):
    x = np.asarray(x); u = x - x.mean()
    v = (u @ u + 2 * sum((1 - q / (lag + 1)) * (u[q:] @ u[:-q]) for q in range(1, lag + 1))) / len(x) ** 2
    return x.mean() / v ** .5


def ic(d, f, y="ret60", least=10):
    """월별 순위상관의 평균과 t값."""
    g = d[[f, y]].dropna().assign(m=d.date.dt.to_period("M"))
    g = g[g.groupby("m")[f].transform("size") >= least]
    r = g.groupby("m")[[f, y]].rank()
    r["m"] = g.m
    c = r.groupby("m").apply(lambda x: x[f].corr(x[y]), include_groups=False).dropna()
    return (c.mean(), nw(c.to_numpy())) if len(c) >= 12 else (np.nan, np.nan)


def edges(d, f, q=5):
    return np.unique(np.nanquantile(d[f], np.linspace(0, 1, q + 1)[1:-1]))


def table(a, b, feats, ic_on=True):
    rows = []
    for f in feats:
        w, l = a[a.ret60 > 0][f].median(), a[a.ret60 <= 0][f].median()
        W, L = a[a.ret60 >= .3][f].median(), a[a.ret60 <= -.2][f].median()
        e = edges(a, f)
        qa = a.groupby(pd.Series(np.searchsorted(e, a[f]), index=a.index).where(a[f].notna())).ret60.mean() * 100
        qb = b.groupby(pd.Series(np.searchsorted(e, b[f]), index=b.index).where(b[f].notna())).ret60.mean() * 100
        o = {"특징": f, "수익": w, "손해": l, "대박+30%": W, "급락-20%": L, "발견_1분위": qa.iloc[0], "발견_5분위": qa.iloc[-1], "검증_1분위": qb.iloc[0], "검증_5분위": qb.iloc[-1]}
        if ic_on:
            o["발견IC"], o["발견t"] = ic(a, f)
            o["검증IC"], o["검증t"] = ic(b, f)
        rows.append(o)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.float_format", lambda v: f"{v:.4g}" if abs(v) >= 1000 else f"{v:.3f}")
    D = load(); out = []
    for m in ("KOSDAQ", "KOSPI"):
        d = D[D.market == m]
        a, b = d[d.date < "2019"], d[d.date >= "2019"]
        for n, x in (("발견 2011-18", a), ("검증 2019-26", b)):
            print(m, n, "신호", len(x), "승률 %.1f%%" % ((x.ret60 > 0).mean() * 100), "평균 %.2f%% 중앙값 %.2f%%" % (x.ret60.mean() * 100, x.ret60.median() * 100), "+30%%이상 %.1f%% / -20%%이하 %.1f%%" % ((x.ret60 >= .3).mean() * 100, (x.ret60 <= -.2).mean() * 100))
        s = table(a, b, STOCK); s["구분"] = "종목"
        fa, fb = d[(d.date >= "2016-04") & (d.date < "2021")], d[d.date >= "2021"]
        f = table(fa, fb, FIN); f["구분"] = "재무(발견2016-20)"
        k = table(a, b, MKT, ic_on=False); k["구분"] = "시장"
        for x in (s.sort_values("발견t"), f.sort_values("발견t"), k):
            print(x.drop(columns="구분").to_string(index=False)); print()
        out.append(pd.concat([s, f, k]).assign(market=m))
        for n, x in (("영업흑자", (fa, fb)),):
            for p, y in zip(("발견", "검증"), x):
                g = y[y["영업이익/시총"].notna()].groupby(y["영업이익/시총"] > 0).ret60.agg(["size", "mean", "median"]); print(m, n, p, (g[["mean", "median"]] * 100).round(2).to_dict("index"))
    pd.concat(out).to_csv("results_winners_losers.csv", index=False, encoding="utf-8-sig")
