"""주가가 높은 신호가 덜 버는 까닭(weak_screen.py buy에서 통과). 주가 자체인지, 시가총액·거래대금·변동성이 대신 나타난 것인지 본다. 40점 이상 신호, 달마다 평균을 빼고 회귀한다.
실행: python research/weak_price.py
결과(2026-12-30): 코스닥에서 주가의 효과는 2013-18년에 몰려 있고(20일 -3.5%p, t -4.0) 2022년 이후에는 +1.4%p로 뒤집힌다. 주가는 시가총액과 상관이 0.7이고, 둘을 함께 넣으면 2019년 이후 주가의 몫은 없다."""
import _root
import numpy as np
import pandas as pd

from weak_power import C, D, PER, R, ahead, c, f, mean, mon, yr
from weak_screen import fit

if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.unicode.east_asian_width", True); vol = C.pct_change(fill_method=None).rolling(60, min_periods=40).std().to_numpy(); u20 = (C / C.shift(20) - 1).to_numpy(); e = [0, 2000, 5000, 10000, 15000, 20000, 30000, 50000, 1e9]; lab = ["~2천", "~5천", "~1만", "~1.5만", "~2만", "~3만", "~5만", "5만~"]
    for mk, sel in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        t, i = np.nonzero(f & sel & (R >= .4)); s = R[t, i] * 100; V = {"주가": D.rawclose[t, i], "시가총액": D.mcap[t, i], "거래대금": D.val20[t, i], "변동성": vol[t, i], "20일 수익률": u20[t, i]}; rk = {n: pd.Series(v).groupby(yr[t]).rank(pct=True).fillna(.5).to_numpy() * 100 for n, v in V.items()}; o = []
        for h in (20, 40):
            y = np.clip(ahead(h, sel)[t, i], -60, 150)
            for p, (a, b) in ({"전체": (2013, 2027)} | PER).items():
                q = {"며칠": h, "기간": p}
                for k, l in enumerate(lab): w = (V["주가"] >= e[k]) & (V["주가"] < e[k + 1]) & np.isfinite(y) & (yr[t] >= a) & (yr[t] < b); v = mean(y[w], mon[t[w]]); q[l] = f"{v[0]:.1f}±{v[1]:.1f}" + (f" ({w.sum()})" if p == "전체" else "")
                o.append(q)
        print(f"\n[{mk} 신호의 주가별 초과수익(%)]\n" + pd.DataFrame(o).to_string(index=False)); print("주가 순위와의 상관", {n: round(float(pd.Series(rk["주가"]).corr(pd.Series(x))), 2) for n, x in rk.items() if n != "주가"}); o = []
        for h in (20, 40):
            y = np.clip(ahead(h, sel)[t, i], -60, 150)
            for name, cols in (("주가만", ["주가"]), ("주가+시총", ["주가", "시가총액"]), ("모두", list(V))):
                for p, (a, b) in ({"전체": (2013, 2027)} | PER).items(): w = np.isfinite(y) & (yr[t] >= a) & (yr[t] < b); B, E = fit(y[w], np.column_stack([s[w], *[rk[n][w] for n in cols]]), mon[t[w]]); o.append({"며칠": h, "넣은 것": name, "기간": p} | {n: f"{B[k + 1] * 100:+.1f} (t {B[k + 1] / E[k + 1]:.1f})" for k, n in enumerate(cols)})
        print(f"[{mk}: 순위가 꼴찌에서 1등으로 갈 때 초과수익의 변화(%p)]\n" + pd.DataFrame(o).fillna("").to_string(index=False))
