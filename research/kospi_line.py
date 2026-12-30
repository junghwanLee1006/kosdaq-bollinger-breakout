"""코스피에서는 상단선(250일선 + z×표준편차)을 1.65보다 낮춰야 신호에 뜻이 생기는가(2026-12-30, 사용자의 짐작). 나머지 규칙과 모델은 3차 그대로다.
실행: python research/kospi_line.py signals          z마다 신호 뒤의 초과수익(코스피, 코스닥). 계좌의 운이 섞이지 않는다
      python research/kospi_line.py quick 0 | quick 0.3   z마다 코스피 계좌 60개(신호를 모두 봄 | 30% 놓침). z도 3차처럼 ±0.15 흔든다
기준(돌리기 전에 정했다)
  짐작이 맞는가: z를 낮출수록 신호의 초과수익이 커지거나, 한 점만 튀지 않고 이웃한 z도 함께 1.65보다 나은 언덕 모양이어야 한다. 계좌는 두 표 모두에서 두 기간 이상 1%p 넘게 낫고 0.5%p 넘게 나쁜 기간이 없어야 한다
  쓸 만한가: 그렇게 고른 코스피 계좌가 2019-26년에 코스피 지수(연 12.8%)를 넘어야 한다. 못 넘으면 지수를 사는 것이 낫다
결과(2026-12-30, 자료는 2026-12-07까지): 짐작은 반만 맞다. 낮춰도 코스피에서 쓸 만해지지는 않는다
  signals: z를 낮춰도 신호가 세지지 않는다. 코스피의 20거래일 초과수익은 z 1.15~1.65에서 0.50~0.55%(오차 0.15)로 같고, 1.0은 0.35%, 0.5는 -0.17%로 약해진다. 오히려 높일수록 세다(2.0은 0.95%, 2.3은 1.05%). 코스닥도 모양이 같고 값은 어느 z에서나 코스피의 2~3배다
  quick:   계좌는 z 1.3이 두 표 모두 기준을 채운다(30% 놓침 8.9/8.0/5.1% 대 1.65의 8.7/6.2/3.2%). 1.0~1.3이 2019년 이후 1.5~3.6%p 낫지만 1.0과 1.15는 2013-18년이 나빠진다. z 2.3도 2019년 이후 더 낫다(10.3/7.9%). 신호의 힘과 어긋나므로 계좌의 운이 섞인 값으로 본다
  쓸 만한가: 가장 나은 값도 2019-26년이 8~10%로 코스피 지수 12.8%에 못 미친다"""
import os
import sys

import numpy as np
import pandas as pd

import _root
import compare as K
import final_strategy3 as F
import kospi_only as O
from final_strategy import MIN_PRICE, MIN_VALUE

Z = (0., .5, .8, 1., 1.15, 1.3, 1.5, 1.65, 1.8, 2., 2.3)


def picks(name, k, gap, turn):
    """compare.signals와 같고, z의 범위만 넓다."""
    D = K._G["D"]; z = K._G["ideas"][name].get("z", 1.65); k = k + z - 1.65
    if "low" not in K._G:
        C, A, B = D.aclose, D.ma250, D.sd250
        with np.errstate(all="ignore"): w = D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE) & D.kosdaq & (C > A - .2 * B); w[0] = False
        t, j = np.nonzero(w); K._G["low"] = t, j, C[t, j], A[t, j], B[t, j], C[t - 1, j], A[t - 1, j], B[t - 1, j], D.val20[t, j] / D.mcap[t, j]
    t, j, c, a, b, c0, a0, b0, v = K._G["low"]; w = (c > a + k * b) & (c0 <= a0 + k * b0) & (c / a - 1 < gap) & (v < turn); return t[w], j[w]


def job(a):
    z, per, seeds = a
    if K.signals is not picks: O.market(O.M[1]); K.signals = picks
    K._G["ideas"][K.BASE] = dict(z=z); o = []
    for k in seeds: e, r = K.run(K.BASE, per, k); q = K.stats(e); o.append({"시장": f"z {z:g}", "기간": per, "계좌": k, "연수익": q["CAGR"], "최대하락": q["MDD"], "샤프": q["Sharpe"], "보유일": (r.t_out - r.t_in).mean()})
    return o


def quick(skip="0.3", workers=3):
    os.environ["COMPARE_SKIP"] = skip; D, tags = O.setup()
    with O.pool(tags, int(workers)) as ex: d = pd.DataFrame([x for o in ex.map(job, [(z, p, s) for z in Z[1:] for p in K.PS for s in K.parts(60)]) for x in o])
    print(f"[코스피 계좌 60개, 신호를 {'모두 봄' if skip == '0' else '30% 놓침'}]\n" + O.wide(d)); print("판정(z 1.65와 견줌)", {m: K.verdict(d.rename(columns={"시장": "규칙"}).replace({"규칙": {"z 1.65": K.BASE}}), m) for m in d.시장.unique() if m != "z 1.65"})


def signals():
    D = F.Data(); C = pd.DataFrame(D.aclose).ffill().to_numpy(); R = np.load(next(K.CACHE.glob("compare_base*_0.npy")), mmap_mode="r"); ok = D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE); a = D.day("2013-01-10"); y = D.dates.year.to_numpy(); o = []
    with np.errstate(all="ignore"): q = ok & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043)
    f = {h: np.full(C.shape, np.nan) for h in (20, 40)}
    for h, x in f.items(): x[:D.T - h - 1] = C[h + 1:] / C[1:D.T - h] - 1
    for n, k in (("코스피", ~D.kosdaq), ("코스닥", D.kosdaq)):
        g = {h: np.nanmean(np.where(ok & k, x, np.nan), 1) for h, x in f.items()}
        for z in Z:
            up = D.aclose > D.ma250 + z * D.sd250; s = q & k & up; s[1:] &= (D.aclose <= D.ma250 + z * D.sd250)[:-1]; s[:a] = False; t, j = np.nonzero(s); w = np.isfinite(R[t, j]); t, j = t[w], j[w]; hi = R[t, j] >= .4; e = dict(시장=n, z=z, 하루신호=len(t) / (D.T - a))
            for h in f:
                x = (f[h][t, j] - g[h][t]) * 100; ym = y[t] * 12 + D.dates.month.to_numpy()[t]
                for lab, u in (("", np.isfinite(x)), (" 40점↑", np.isfinite(x) & hi)): G = pd.DataFrame(dict(m=ym[u], x=x[u] - x[u].mean())).groupby("m").x.sum(); e[f"{h}일{lab}"] = f"{x[u].mean():.2f}±{(G ** 2).sum() ** .5 / u.sum():.2f}"
                for p, (b, c) in {"13-18": (2013, 2019), "19-26": (2019, 2027), "22-26": (2022, 2027)}.items():
                    if h == 40: e[f"40일 {p}"] = round(np.nanmean(x[(y[t] >= b) & (y[t] < c)]), 1)
            o.append(e)
    print(pd.DataFrame(o).round(1).to_string(index=False))


if __name__ == "__main__": pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); globals()[sys.argv[1]](*sys.argv[2:])
