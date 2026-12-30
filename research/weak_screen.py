"""점수가 같아도 덜 버는 상태가 더 있는지 훑는다. 250일선 규칙(weak_points.py)을 찾은 방법을 여러 상태에 똑같이 쓴다.
  hold: 신호(40점 이상) 뒤 120거래일 안이고 점수가 있는 종목의 상태. 팔거나 먼저 바꿀 종목을 찾는다
  buy:  매수 신호(40점 이상)의 상태. 사지 말아야 할 신호를 찾는다
방법: 20거래일 초과수익(다음 날 종가부터, 같은 시장 거래 대상의 평균과 견줌) = 달마다의 평균 + 점수 + 250일선 아래 여부 + 상태가 하위 20%인지 + 상위 20%인지. 가운데 60%와 견준 차이를 본다. 오차는 달마다 묶는다.
통과 기준(돌리기 전에 정했다): 코스닥 전체 기간의 t가 3 이상, 2013-18과 2019-26의 부호가 같고, 코스피에서도 같은 부호로 t가 2 이상. 상태 40개 안팎을 양쪽으로 보므로 우연히 통과할 것은 0.1개가 안 된다.
실행: python research/weak_screen.py hold | buy   (동시에 돌려도 된다)
결과(2026-12-30): 상태 73개를 양쪽으로 146번 보아 6개가 통과했다. 계좌에 넣어 채택한 것은 없다.
  buy   20일 수익률 상위 20%가 +2.1%p(코스피 +1.4): 점수에 더하면 매매가 늘고 하락이 깊어져 탈락(idea_power.py)
        주가 상위 20%가 -1.9%p(코스피 -0.9): 2022년 이후 코스닥 신호에서는 사라져 탈락(weak_price.py, idea_price.py)
  hold  하루 점수가 5일 점수보다 높은 종목 +0.5%p: 계좌 차이가 +0.2/+0.1/+1.4%p로 기준 미달(idea_fresh.py)
        시가총액과 주가가 낮은 종목이 더 번다: 2022년 이후 사라짐. 살 수 있는 금액도 줄어 시험하지 않았다
        지수가 60일선보다 크게 아래일 때 -0.7%p: 시장이 나쁠 때 쉬는 규칙은 v3-regime에서 이미 탈락했다"""
import _root
import sys
import warnings

import numpy as np
import pandas as pd

import final_strategy3 as F
from build_cache import CACHE

warnings.filterwarnings("ignore"); PER = {"13-18": (2013, 2019), "19-26": (2019, 2027), "22-26": (2022, 2027)}


def since(f, c, t, i, near=120):
    """마지막 신호 뒤 며칠째인지, 그때부터의 수익률과 고점에서 내려온 정도."""
    n = np.full(f.shape, 999, np.int32); top = np.full(f.shape, np.nan, np.float32); p0 = top.copy()
    for d in range(1, len(f)):
        new = f[d - 1]; n[d] = np.where(new, 1, np.minimum(n[d - 1] + 1, 999)); p0[d] = np.where(new, c[d - 1], p0[d - 1]); top[d] = np.where(new, np.fmax(c[d - 1], c[d]), np.fmax(top[d - 1], c[d]))
    return n, (c / p0 - 1), (c / top - 1)


def states(D, side, f, R, H):
    C = pd.DataFrame(D.aclose).ffill(); c = C.to_numpy(); r = C.pct_change(fill_method=None); V = pd.DataFrame(D.value); mv = lambda n: V.rolling(n, min_periods=n // 2).mean(); up = lambda n: (C / C.shift(n) - 1).to_numpy(); sd = lambda n: r.rolling(n, min_periods=n * 2 // 3).std(); hi, lo, op = D.ahigh, D.alow, D.aopen; rng = np.where(hi > lo, hi - lo, np.nan)
    X = {"5일 수익률": up(5), "20일 수익률": up(20), "60일 수익률": up(60), "120일 수익률": up(120), "250일 수익률": up(250), "20일 변동성": sd(20).to_numpy(), "60일 변동성": sd(60).to_numpy(), "변동성이 커짐(20일/120일)": (sd(20) / sd(120)).to_numpy(), "20일 가운데 가장 크게 오른 날": r.rolling(20).max().to_numpy(), "20일 가운데 가장 크게 내린 날": r.rolling(20).min().to_numpy(),
         "거래대금 5일/60일": (mv(5) / mv(60)).to_numpy(), "거래대금 20일/250일": (mv(20) / mv(250)).to_numpy(), "거래대금(20일 평균)": D.val20, "시가총액": D.mcap, "회전율": D.val20 / D.mcap, "20일선에서 떨어진 정도": c / D.ma(20) - 1, "60일선에서 떨어진 정도": c / D.ma(60) - 1, "120일선에서 떨어진 정도": c / D.ma(120) - 1, "250일선에서 떨어진 정도": c / D.ma250 - 1, "250일선의 기울기(20일)": D.ma250 / pd.DataFrame(D.ma250).shift(20).to_numpy() - 1, "밴드 폭": D.sd250 / D.ma250,
         "250일 고점 대비": (C / C.rolling(250, min_periods=200).max()).to_numpy(), "하루 점수 - 5일 점수": R - H, "점수의 20일 변화": H - pd.DataFrame(H).shift(20).to_numpy(), "주가": D.rawclose, "오른 날의 비율(20일)": (r > 0).rolling(20).mean().to_numpy(), "거래대금이 실린 상승(20일)": ((np.sign(r) * V).rolling(20).sum() / V.rolling(20).sum()).to_numpy(), "종가의 하루 안 자리(5일 평균)": pd.DataFrame((D.aclose - lo) / rng).rolling(5, min_periods=3).mean().to_numpy()}
    K = {m: D.index[m].ffill() for m in ("KOSDAQ", "KOSPI")}; own = lambda g: np.where(D.kosdaq, np.broadcast_to(g(K["KOSDAQ"]).to_numpy()[:, None], c.shape), np.broadcast_to(g(K["KOSPI"]).to_numpy()[:, None], c.shape)); W = {"지수의 60일선에서 떨어진 정도": own(lambda k: k / k.rolling(60).mean() - 1), "지수의 20일 수익률": own(lambda k: k / k.shift(20) - 1)}
    n, g, dd = since(f, c, None, None)
    if side == "hold": X |= {"신호 뒤 수익률": g, "신호 뒤 고점에서 내려온 정도": dd}; W |= {"신호 뒤 날수": n.astype(float)}
    else:
        cnt = pd.DataFrame(f.astype(np.float32)).rolling(120, min_periods=1).sum().to_numpy(); day = np.where(D.kosdaq, (f & D.kosdaq).sum(1)[:, None], (f & ~D.kosdaq).sum(1)[:, None]).astype(float)
        X |= {"신호일 상승률": r.to_numpy(), "신호일 거래대금/60일": (V / mv(60)).to_numpy(), "신호일 종가의 자리": (D.aclose - lo) / rng, "신호일 윗꼬리": hi / D.aclose - 1, "신호일 시가 갭": op / C.shift(1).to_numpy() - 1, "신호일 하루 폭": rng / D.aclose, "상단선을 넘은 정도": (c - D.ma250) / D.sd250}; W |= {"120일 안의 신호 횟수": cnt, "지난 신호 뒤 날수": n.astype(float), "그날 신호 수": day}
    return X, W


def fit(y, Z, m):
    """달마다 평균을 빼고 회귀한다. 반환: 계수와 달로 묶은 오차."""
    u, k = np.unique(m, return_inverse=True); n = np.bincount(k).astype(float); mean = lambda v: np.bincount(k, v) / n; Z = np.column_stack([z - mean(z)[k] for z in Z.T]); y = y - mean(y)[k]; A = np.linalg.pinv(Z.T @ Z); b = A @ (Z.T @ y); e = Z * (y - Z @ b)[:, None]; s = np.column_stack([np.bincount(k, q) for q in e.T]); return b, np.sqrt(np.diag(A @ (s.T @ s) @ A))


def main(side, h=20):
    D = F.Data(); base = lambda d: np.load(next(CACHE.glob(f"compare_base*_{d}.npy")), mmap_mode="r"); R, H = base(0), np.asarray(base(5)); A = F.absent(D); ok = D.universe(min_value=3e8, min_price=1000); up = D.aclose > D.ma250 + 1.65 * D.sd250; c = pd.DataFrame(D.aclose).ffill().to_numpy(); yr = D.dates.year.to_numpy(); mon = yr * 12 + D.dates.month.to_numpy(); a = D.day("2013-01-10")
    f = ok & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043) & np.isfinite(R) & (R >= .4); f[1:] &= up[1:] & (D.aclose <= D.ma250 + 1.65 * D.sd250)[:-1]; f[0] = False; X, W = states(D, side, f, np.where(np.isfinite(R), R, np.nan), H); raw = np.full(c.shape, np.nan); raw[:-h - 1] = c[h + 1:] / c[1:-h] - 1
    P = f.copy() if side == "buy" else (since(f, c, None, None)[0] <= 120) & (A == 0) & np.isfinite(D.aopen); P[:a] = False; P &= np.isfinite(raw); T = {}
    for mk, sel in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        x = (raw - np.nanmean(np.where(ok & sel, raw, np.nan), 1)[:, None]) * 100; t, i = np.nonzero(P & sel); y = np.clip(x[t, i], -50, 100); s = H[t, i] * 100 if side == "hold" else R[t, i] * 100; b = (D.aclose[t, i] < D.ma250[t, i]).astype(float); T[mk] = {}; pool = np.where(ok & sel, 1., np.nan)
        for n, M in (X | W).items():
            q = (pd.DataFrame(np.where(ok & sel | P & sel, M, np.nan)).rank(axis=1, pct=True).to_numpy()[t, i] if side == "x" else pd.Series(M[t, i]).groupby(yr[t]).rank(pct=True).to_numpy()) if n in X else pd.Series(M[t, i]).rank(pct=True).to_numpy(); g = np.isfinite(q); o = {}
            for p, (u, v) in ({"전체": (2013, 2027)} | PER).items():
                w = g & (yr[t] >= u) & (yr[t] < v); B, E = fit(y[w], np.column_stack([s[w], b[w], q[w] <= .2, q[w] > .8]).astype(float) if side == "hold" else np.column_stack([s[w], q[w] <= .2, q[w] > .8]).astype(float), mon[t[w]]); o[p] = B[-2:], E[-2:]
            T[mk][n] = o
        print(mk, "표본", len(t))
    L = []
    for n in X | W:
        for e, lab in ((0, "하위 20%"), (1, "상위 20%")):
            d, k = T["코스닥"][n], T["코스피"][n]; z = lambda q, p: q[p][0][e] / max(q[p][1][e], 1e-9); td, tk = z(d, "전체"), z(k, "전체"); same = np.sign(d["13-18"][0][e]) == np.sign(d["19-26"][0][e]) == np.sign(k["전체"][0][e]); L.append({"상태": n, "쪽": lab, "코스닥": d["전체"][0][e], "t": td, **{p: d[p][0][e] for p in PER}, "코스피": k["전체"][0][e], "t ": tk, "통과": "통과" if abs(td) >= 3 and same and abs(tk) >= 2 else "아까움" if abs(td) >= 2 and same and abs(tk) >= 1.5 else ""})
    L = pd.DataFrame(L).sort_values("t", key=lambda v: -v.abs()); print(f"[{side}] 가운데 60%와 견준 {h}거래일 수익 차이(%p)"); print(L.head(34).round(2).to_string(index=False)); print("통과", (L.통과 == "통과").sum(), "아까움", (L.통과 == "아까움").sum(), "/", len(L))


if __name__ == "__main__": pd.set_option("display.width", 220); pd.set_option("display.unicode.east_asian_width", True); main(sys.argv[1])
