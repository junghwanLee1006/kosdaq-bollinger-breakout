"""3일 유지 돌파 종목의 매도를 학습한다. 해마다 그 전까지 끝난 거래로만 다시 배운다(2014년부터). 두 시장의 신호를 모아 배우고, 성과는 시장별로 본다.
타이밍: 보유 중 매일 종가 뒤, 다음 날 시가부터 10거래일 수익률을 예측해 0 이하면 다음 날 시가에 판다. 목표가: 살 때 60거래일 안의 최고가(중앙값)를 예측해 그 값에 지정가로 판다. 둘 다 최대 60거래일."""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from engine import COMMISSION
from exit_engine import Trades
from exit_search import met
from final_strategy import SLIP
from hold3 import GROUPS, SPLIT, START, signal
from short_lib import Short, lag

warnings.filterwarnings("ignore")
W, H, SEEDS = 60, 10, 20


def model(**k): return HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=500, l2_regularization=10., random_state=0, **k)


def timing_exit(X, kstar):
    """보유 kstar일째 종가를 보고 다음 매매 가능일 시가에 판다. 상장폐지되면 마지막 종가."""
    D, n = X.D, len(X.t); tout, pout, known, closed = np.full(n, D.T), np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool)
    for q in np.flatnonzero(X.buyable):
        j, i = X.j[q], X.i[q]; x = i + 1; end = i + kstar[q] + 1
        while x < D.T and np.isfinite(D.aclose[x, j]) and (x < end or not X.ok[x, j]): x += 1
        if x >= D.T: continue
        if np.isfinite(D.aclose[x, j]): p, known[q] = D.aopen[x, j], True
        else: x -= 1; p = D.aclose[x, j]
        tout[q], pout[q], closed[q] = x, p * (1 - SLIP) * (1 - COMMISSION - D.tax[x]), True
    return tout, pout, known, closed, np.full(n, "모델", object)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40)
    S = Short(); D = S.D; C, O = S.C, S.O; s0, sp = D.day(START), D.day(SPLIT); r = C / lag(C, 1) - 1; roll = lambda x, n, f: getattr(pd.DataFrame(x).rolling(n, min_periods=n // 2), f)().to_numpy(np.float32)
    ix = {m: np.log(D.index[m].ffill()) for m in ("KOSPI", "KOSDAQ")}; mk = lambda f: np.stack([f(ix["KOSPI"]).to_numpy(), f(ix["KOSDAQ"]).to_numpy()], 1); m5, m20, up = mk(lambda x: x - x.shift(5)), mk(lambda x: x - x.shift(20)), mk(lambda x: (x > x.rolling(120).mean()) * 1.)
    M = {"z": (C - D.ma250) / D.sd250, "gap": C / D.ma250 - 1, "r1": r, "r5": C / lag(C, 5) - 1, "r20": C / lag(C, 20) - 1, "sd20": roll(r, 20, "std"), "sd60": roll(r, 60, "std"), "hi20": C / roll(C, 20, "max") - 1, "vr": D.value / D.val20, "turn": D.val20 / D.mcap}
    X = Trades(D, START, signal(D)); n = len(X.t); K = np.arange(W - 1); d = X.i[:, None] + K; e = np.minimum(d, D.T - 1); jj = X.j[:, None]; kq = D.kosdaq[X.t, X.j].astype(int)
    c = np.where(d < D.T, C[e, jj], np.nan); peak = np.fmax.accumulate(np.fmax(c, X.o0[:, None]), 1); F = [np.broadcast_to(K + 1., c.shape), c / X.o0[:, None] - 1, c / peak - 1, *[v[e, jj] for v in M.values()], *[v[e, kq[:, None]] for v in (m5, m20, up)], np.broadcast_to(kq[:, None] * 1., c.shape)]
    names = ["보유일", "매수가 대비", "고점 대비", *M, "지수5일", "지수20일", "지수 상승추세", "코스닥"]; F = np.stack(F, -1).astype(np.float32); a, b = np.minimum(d + 1, D.T - 1), np.minimum(d + 1 + H, D.T - 1)
    y = np.where(d + 1 + H < D.T, S.so[b, jj] / S.so[a, jj] - 1, np.nan); y = np.clip(y, -.5, .5); done = S.so_i[b, jj]; live = np.isfinite(c) & X.buyable[:, None]; pred = np.full(c.shape, np.inf, np.float32); rng = np.random.default_rng(0)
    hi = np.where(X.i[:, None] + np.arange(W) < D.T, S.H[np.minimum(X.i[:, None] + np.arange(W), D.T - 1), jj], np.nan); top = np.nanmax(hi, 1) / X.o0 - 1; G = np.stack([*[v[X.t, X.j] for v in M.values()], *[v[X.t, kq] for v in (m5, m20, up)], kq], -1); goal = np.full(n, np.nan); ic, imp = [], np.zeros(len(names))
    for yr in range(2014, 2027):
        cut, nxt = D.day(f"{yr}-01-01"), D.day(f"{yr + 1}-01-01"); tr = np.argwhere(live & np.isfinite(y) & (done < cut)); tr = tr[rng.choice(len(tr), min(len(tr), 300_000), replace=False)]; te = np.argwhere(live & (d >= cut) & (d < nxt))
        g = model().fit(F[tr[:, 0], tr[:, 1]], y[tr[:, 0], tr[:, 1]]); P = g.predict(F[te[:, 0], te[:, 1]]); pred[te[:, 0], te[:, 1]] = P; z = y[te[:, 0], te[:, 1]]; w = np.isfinite(z); ic.append((yr, pd.Series(P[w]).corr(pd.Series(z[w]), method="spearman"), (P <= 0).mean() * 100, z[w & (P <= 0)].mean() * 100, z[w & (P > 0)].mean() * 100))
        if yr >= 2019:
            q = rng.choice(len(te), min(len(te), 60_000), replace=False); T0 = F[te[q, 0], te[q, 1]]; b0 = np.corrcoef(g.predict(T0), np.nan_to_num(y[te[q, 0], te[q, 1]]))[0, 1]
            for f in range(len(names)): T1 = T0.copy(); T1[:, f] = rng.permutation(T1[:, f]); imp[f] += b0 - np.corrcoef(g.predict(T1), np.nan_to_num(y[te[q, 0], te[q, 1]]))[0, 1]
        t0 = X.buyable & (X.i + W < cut); t1 = (X.t >= cut) & (X.t < nxt); goal[t1] = model(loss="quantile", quantile=.5).fit(G[t0], top[t0]).predict(G[t1])
    print("== 타이밍 모델: 연도, 예측과 실제의 순위 상관, 매도 신호 비율 %, 매도 신호 뒤 10일 수익률 %, 보유 신호 뒤 10일 수익률 %"); print(pd.DataFrame(ic).round(3).to_string(index=False, header=False)); print("중요도(순서)", [names[f] for f in np.argsort(-imp)[:8]])
    w = (X.t >= sp) & (X.i + W < D.T) & X.buyable; print("== 목표가 모델 2019~: 예측과 실제 최고가의 순위 상관", round(pd.Series(goal[w]).corr(pd.Series(top[w]), method="spearman"), 3), "| 예측 목표가 도달 비율 %", round((top[w] >= goal[w]).mean() * 100, 1), "| 예측 중앙값 %", round(np.median(goal[w]) * 100, 1))
    first = lambda p: np.where((p <= 0).any(1), (p <= 0).argmax(1), W - 1); ks = first(pred); fake = ks.copy(); ey = D.dates[X.t].year.to_numpy()
    for u in np.unique(ey): q = np.flatnonzero(ey == u); fake[q] = ks[rng.permutation(q)]                  # 같은 해 거래끼리 파는 날만 뒤섞는다(보유일 분포는 그대로)
    out, cur = [], {}; dt = D.dates[sp:]; mo = pd.factorize(dt.to_period("M"))[0]
    for gr in GROUPS:
        sg = signal(D, 3, gr); now = Trades(D, START, signal(D, 1, gr)); V = Trades(D, START, sg); at = {(t, j): q for q, (t, j) in enumerate(zip(X.t, X.j))}; ii = np.array([at[z] for z in zip(V.t, V.j)]); Q = {"돌파 즉시, 40일": (now, now.exits(days=40)), "3일 유지, 20일": (V, V.exits(days=20)), "3일 유지, 40일": (V, V.exits(days=40)), "3일 유지, 60일": (V, V.exits(days=60)), "타이밍 학습": (V, timing_exit(V, ks[ii])), "타이밍 가짜(뒤섞음)": (V, timing_exit(V, fake[ii]))}
        V2 = Trades(D, START, sg); V2.v = np.nan_to_num(goal[ii], nan=9.); Q["목표가 학습"] = (V2, V2.exits(vtp=1., days=W))
        for lab, (T, ex) in Q.items():
            E = np.stack([T.simulate(ex, seed=q) for q in range(SEEDS)])[:, sp - 1 - s0:]; keep, ret = T.trade_returns(ex); q = T.t[keep] >= sp; h = np.minimum(ex[0][keep], D.T - 1) - T.i[keep]; m = met(E); cur[gr, lab] = np.log(E).mean(0)
            out.append(dict(시장=gr, 매도=lab, 연수익=m["CAGR"], 최대하락=m["MDD"], 샤프=m["Sharpe"], 거래=int(q.sum()), 평균=ret[q].mean() * 100, 중앙=np.median(ret[q]) * 100, 승률=(ret[q] > 0).mean() * 100, 보유일=h[q].mean()))
    o = pd.DataFrame(out); o.round(3).to_csv("results_hold3_learn.csv", index=False, encoding="utf-8-sig"); print("== 2019년 이후 계좌(20종목)와 거래"); print(o.round(2).to_string(index=False))
    for gr in GROUPS:
        for u, v in (("3일 유지, 40일", "돌파 즉시, 40일"), ("타이밍 학습", "3일 유지, 40일"), ("타이밍 학습", "3일 유지, 60일"), ("타이밍 학습", "타이밍 가짜(뒤섞음)"), ("목표가 학습", "3일 유지, 60일"), ("3일 유지, 40일", "코스피 지수")): z = pd.Series(np.diff(cur[gr, u] - (ix["KOSPI"].to_numpy()[sp - 1:] if v == "코스피 지수" else cur[gr, v]))).groupby(mo).sum(); print(f"{gr}: {u} - {v}: 연 {z.mean() * 1200:+.1f}%p, t {z.mean() / z.std() * len(z) ** .5:.1f}")
