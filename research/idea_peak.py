"""익절을 수익률이 아니라 점수와 고점 대비 하락률로 정하는 규칙(2026-12-30, 사용자의 제안).
크게 오르는 종목은 그대로 두고, 한 번 오른 뒤 꺾였고 점수도 낮은 종목만 판다는 생각이다. 새 신호가 있든 없든 판다.
꺾임: 산 뒤 고점이 산 값보다 20% 넘게 높았고, 지금도 이익이지만, 고점에서 정한 만큼 내려온 종목
본안(돌리기 전에 정했다): 고점에서 15% 내려왔고 5일 평균 점수가 50점보다 낮으면 다음 날 종가에 판다. 나머지는 이웃 값이다.
먼저 바꾸기: 팔지는 않고, 250일선 아래 종목처럼 교체의 점수 차이 20점을 요구하지 않는다. 바꿔 살 것이 있을 때만 판다.
실행: python research/idea_peak.py held | wide   그런 종목이 그 뒤 얼마를 버는지(held: 계좌 60개의 보유일, wide: 신호 뒤 120일 안의 종목 전체와 코스피)
      python compare.py idea_peak all | python compare.py idea_peak   계좌 비교
채택 기준(돌리기 전에 정했다): 계좌 비교가 신호 전부와 30% 놓침 양쪽에서 compare.py의 기준을 통과하고, 이웃 값도 같은 방향이어야 한다.
  그리고 그 상태의 종목이 바로 팔기라면 0보다, 먼저 바꾸기라면 시장 평균보다 뚜렷하게(오차의 2배 넘게) 못 벌어야 하고 코스피에서도 같은 부호여야 한다.
결과(2026-12-30): 열 가지 모두 탈락. 정해진 수익률에서 파는 익절(idea_profit.py)보다는 훨씬 덜 나쁘지만 지금보다 나은 것은 없다.
  계좌 60개, 2013-18/2019-26/2022-26, 괄호는 신호를 모두 볼 때: 지금 19.0/22.3/18.9 (21.1/25.5/21.9), 본안 19.0/20.6/16.9 (21.3/23.9/20.4), 먼저 바꾸기 19.0/21.9/18.3 (21.1/25.1/21.7)
  최대 하락도 -15%에 점수를 안 볼 때만 2019-26년이 -41에서 -35~-37%로 줄고, 2022-26년은 모두 조금 깊어진다
  wide: 신호 뒤 종목 전체에서 본안의 상태는 20거래일 수익이 코스닥 -0.5%(오차 0.9), 코스피 -0.4%(0.9)로 0과 다르지 않다. 시장 평균보다는 0.6%(0.4), 0.7%(0.5) 못하지만 오차의 2배에 못 미친다
  held: 계좌가 실제로 그 상태의 종목을 든 것은 14년에 14번쯤이고, 처음 걸린 날 팔았다면 그 뒤 20거래일의 4.2%(가운데 값 3.2%)를 놓쳤다. 가장 큰 둘을 빼도 0.9%라 팔아서 얻을 것이 없다"""
import os
import sys
from functools import partial

import numpy as np
import pandas as pd

import _root
import final_strategy3 as F
from build_cache import CACHE

UP = .2


def held(D):
    """보유 종목의 점수(5일 평균)."""
    if not hasattr(D, "held"): D.held = np.load(next(CACHE.glob("compare_base*_5.npy")), mmap_mode="r")
    return D.held


def turned(x, D, t, j, p):
    """한 번 20% 넘게 오른 뒤 고점에서 x만큼 내려왔고 아직 이익인지."""
    c, top = D.aclose[t, j], np.nanmax(D.aclose[p["t"]:t + 1, j]); return p["px"] < c <= top * (1 - x) and top >= p["px"] * (1 + UP)


def sell(x, s, D, t, j, p): return turned(x, D, t, j, p) and held(D)[t, j] < s
def first(x, s, D, t, j, p, h): return h - F.SWAP if turned(x, D, t, j, p) and h < s else h


L = lambda x, s: dict(leave=partial(sell, x, s))
IDEAS = {"-15%, 50점 미만 팔기": L(.15, .5), "-10%, 50점 미만": L(.10, .5), "-20%, 50점 미만": L(.20, .5), "-15%, 40점 미만": L(.15, .4), "-15%, 60점 미만": L(.15, .6), "-15%, 점수 안 봄": L(.15, 9), "-25%, 점수 안 봄": L(.25, 9), "하락 안 봄, 50점 미만": L(-9, .5),
         "-15%, 50점 미만 먼저 바꾸기": dict(mark=partial(first, .15, .5)), "-15% 먼저 바꾸기": dict(mark=partial(first, .15, 9))}

DROP, SCORE = (-25, -15, -10, -5), (40, 60, 80)


def grid(D, t, j, w, top, drop, title):
    """고점에서 내려온 정도 × 점수. 칸마다 그 뒤 20거래일의 수익률과 시장 평균을 뺀 값(%), 오차는 달마다 묶는다."""
    C = pd.DataFrame(D.aclose).ffill().to_numpy(); h = 20; raw = np.full(C.shape, np.nan); raw[:D.T - h - 1] = (C[h + 1:] / C[1:D.T - h] - 1) * 100; ok = D.universe(min_value=3e8, min_price=1000); m = D.dates.year.to_numpy()[t] * 12 + D.dates.month.to_numpy()[t]
    x = raw[t, j]; e = x - np.where(D.kosdaq[t, j], np.nanmean(np.where(ok & D.kosdaq, raw, np.nan), 1)[t], np.nanmean(np.where(ok & ~D.kosdaq, raw, np.nan), 1)[t]); s = held(D)[t, j] * 100; q = np.digitize(drop, DROP); z = np.digitize(s, SCORE); O = []
    dn, sn = ["-25% 넘게", "-15~-25%", "-10~-15%", "-5~-10%", "0~-5%"], ["40점 미만", "40~60", "60~80", "80점 이상"]

    def cell(g):
        g = g & np.isfinite(x) & np.isfinite(e)
        if g.sum() < 60: return "적음"
        def one(v): u = pd.DataFrame(dict(m=m[g], a=w[g] * v[g], w=w[g])).groupby("m").sum(); k = u.a.sum() / u.w.sum(); return f"{k:+.1f}±{((u.a - k * u.w) ** 2).sum() ** .5 / u.w.sum():.1f}"
        return f"{one(x)} | {one(e)}"
    a = top >= UP * 100
    for i, n in enumerate(dn): O.append({"고점에서": n, "몫%": round(w[a & (q == i)].sum() / w.sum() * 100, 1), **{k: cell(a & (q == i) & (z == c)) for c, k in enumerate(sn)}, "모두": cell(a & (q == i))})
    print(f"\n[{title}] 산 뒤 20% 넘게 올랐던 종목. 그 뒤 20거래일 수익률 | 시장 평균을 뺀 값\n" + pd.DataFrame(O).to_string(index=False)); g = a & (drop <= -15) & (s < 50)
    y = D.dates.year.to_numpy()[t]; print("본안의 상태(-15% 넘게, 50점 미만):", {n: cell(g & (y >= lo) & (y < hi)) for n, (lo, hi) in {"전체": (2013, 2027), "13-18": (2013, 2019), "19-26": (2019, 2027), "22-26": (2022, 2027)}.items()})


def main(what):
    import compare as K
    if what == "held":
        os.environ["COMPARE_SKIP"] = "0"; from weak_profit import days_held; os.environ["COMPARE_SKIP"] = "0"; D, t, j, s, w = days_held(); C = pd.DataFrame(D.aclose).ffill().to_numpy(); top = np.array([C[a:b + 1, i].max() for a, b, i in zip(s, t, j)]); g = C[t, j] > C[s, j]
        t, j, s, w, top = (v[g] for v in (t, j, s, w, top)); grid(D, t, j, w, (top / C[s, j] - 1) * 100, (C[t, j] / top - 1) * 100, "보유일(아직 이익)"); return
    D = F.Data(); C = pd.DataFrame(D.aclose).ffill().to_numpy(); a = D.day("2013-01-10"); line = D.ma250 + 1.65 * D.sd250; f = D.universe(min_value=3e8, min_price=1000) & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043) & (D.aclose > line); f[1:] &= (D.aclose <= line)[:-1]; f[:a] = False
    for m, mk in (("코스닥 신호 뒤 120일 안", D.kosdaq), ("코스피 신호 뒤 120일 안", ~D.kosdaq)):
        top, now, drop = (np.full(C.shape, np.nan) for _ in range(3))
        for t, j in zip(*np.nonzero(f & mk)):
            c = C[t + 1:t + 121, j]
            if len(c): p = np.maximum.accumulate(c); top[t + 1:t + 121, j], now[t + 1:t + 121, j], drop[t + 1:t + 121, j] = (p / c[0] - 1) * 100, c / c[0] - 1, (c / p - 1) * 100
        t, j = np.nonzero((now > 0) & np.isfinite(D.aopen) & (F.absent(D) == 0)); grid(D, t, j, np.ones(len(t)), top[t, j], drop[t, j], m + "(아직 이익)")


if __name__ == "__main__": pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); main(sys.argv[1])
