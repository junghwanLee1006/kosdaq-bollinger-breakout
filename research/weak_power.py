"""힘 있게 오르며 돌파한 신호를 모델이 낮게 보는 문제를 자세히 잰다(weak_screen.py buy에서 통과한 상태).
매수 신호 전체(40점 미만도 넣음)를 점수와 신호일까지의 수익률로 나눠 본다. 초과수익은 다음 날 종가부터, 같은 시장 거래 대상의 평균과 견준다. ±는 달로 묶은 오차.
실행: python research/weak_power.py
결과(2026-12-30): 40점 이상인 코스닥 신호끼리는 20~40거래일 평균 초과수익이 점수와 거의 상관없고, 앞 10~20일 수익률이 꼴찌에서 1등으로 가면 2~3%p 는다. 그렇다고 점수가 쓸모없는 것은 아니다. 계좌에서 순서를 무작위로 섞으면 연 5~9%p 나빠진다(idea_order.py).
점수가 높은 종목은 덜 출렁이고, 산 뒤에도 점수가 높게 남아 오래 들고 가기 때문으로 보인다. 신호의 평균 수익만으로 규칙을 정하면 안 된다."""
import _root
import warnings

import numpy as np
import pandas as pd

import final_strategy3 as F
from build_cache import CACHE
from weak_screen import PER, fit

warnings.filterwarnings("ignore"); D = F.Data(); R = np.load(next(CACHE.glob("compare_base*_0.npy")), mmap_mode="r"); ok = D.universe(min_value=3e8, min_price=1000); up = D.aclose > D.ma250 + 1.65 * D.sd250; C = pd.DataFrame(D.aclose).ffill(); c = C.to_numpy(); yr = D.dates.year.to_numpy(); mon = yr * 12 + D.dates.month.to_numpy()
f = ok & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043) & np.isfinite(R); f[1:] &= up[1:] & (D.aclose <= D.ma250 + 1.65 * D.sd250)[:-1]; f[:D.day("2013-01-10")] = False
def mean(x, m): u = pd.DataFrame(dict(m=m, x=x)).groupby("m").x.agg(["sum", "size"]); v = u["sum"].sum() / u["size"].sum(); return v, ((u["sum"] - v * u["size"]) ** 2).sum() ** .5 / u["size"].sum()


def ahead(h, sel): raw = np.full(c.shape, np.nan); raw[:-h - 1] = c[h + 1:] / c[1:-h] - 1; return (raw - np.nanmean(np.where(ok & sel, raw, np.nan), 1)[:, None]) * 100


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.unicode.east_asian_width", True); U = {n: (C / C.shift(n) - 1).to_numpy() * 100 for n in (3, 5, 10, 20, 40, 60)}; e = [-99, 5, 10, 15, 20, 30, 999]; lab = ["5% 미만", "5~10", "10~15", "15~20", "20~30", "30% 이상"]
    for mk, sel in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        t, i = np.nonzero(f & sel); s = R[t, i] * 100; o = []
        for h in (20, 40):
            y = np.clip(ahead(h, sel)[t, i], -60, 150)
            for a, b in ((0, 40), (40, 70), (70, 101), (40, 101)):
                q = {"며칠": h, "점수": f"{a}~{min(b, 100)}"}
                for k, l in enumerate(lab): w = (s >= a) & (s < b) & (U[20][t, i] >= e[k]) & (U[20][t, i] < e[k + 1]) & np.isfinite(y); v = mean(y[w], mon[t[w]]); q[l] = f"{v[0]:.1f}±{v[1]:.1f} ({w.sum()})"
                o.append(q)
        print(f"\n[{mk} 매수 신호: 점수와 20일 수익률별 초과수익(%), 괄호는 건수]\n" + pd.DataFrame(o).to_string(index=False)); o = []
        for h in (10, 20, 40):
            y = np.clip(ahead(h, sel)[t, i], -60, 150)
            for n in U:
                g = (s >= 40) & np.isfinite(y); r = pd.Series(U[n][t, i]).rank(pct=True).to_numpy(); q = {"뒤": h, "앞 며칠 수익률": n}
                for p, (a, b) in ({"전체": (2013, 2027)} | PER).items(): w = g & (yr[t] >= a) & (yr[t] < b); B, E = fit(y[w], np.column_stack([s[w], r[w] * 100]), mon[t[w]]); q |= {p: B[1] * 100, f"t {p}": B[1] / E[1]} if p == "전체" else {p: B[1] * 100}; q |= {"점수 100점의 값": B[0] * 100} if p == "전체" else {}
                o.append(q)
        print(f"\n[{mk}: 수익률 순위가 꼴찌에서 1등으로 가면 초과수익이 몇 %p 느나, 점수를 고정]\n" + pd.DataFrame(o).round(1).to_string(index=False))
    print("\n코스닥 신호에서 점수와 앞 20일 수익률의 순위 상관", pd.Series(s := R[f & D.kosdaq]).corr(pd.Series(U[20][f & D.kosdaq]), method="spearman").round(2))
