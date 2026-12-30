"""바꿔 살 신호가 끊기면 오른 종목도 팔 길이 없다. 이것이 실제로 손해인지 잰다(2026-12-30, 사용자의 지적).
규칙상 파는 때는 '바꿀 때'와 '점수가 5거래일 내내 없을 때'뿐이라, 새 매수 신호가 없는 동안에는 이익이 난 종목도 그대로 들고 있다.
가뭄: 살 수 있는 새 신호(40점 이상, 1,000원 이상)가 마지막으로 나온 날부터 지난 거래일 수.
팔아도 바꿔 살 종목이 없으므로 돈은 현금으로 남는다. 그래서 초과수익이 아니라 '그냥 들고 있을 때의 수익'이 0보다 작은지를 본다.
  often: 가뭄이 얼마나 자주, 길게 생기는지와 그때의 시장
  after: 이익이 난 보유 종목을 가뭄 때 들고 있으면 그 뒤 얼마를 버는지. '다음 신호까지'는 다음 신호가 나온 다음 날 종가까지다(그때부터는 바꿀 수 있다)
  back:  한때 크게 오른 종목이 팔 때까지 이익을 얼마나 되돌려 주는지, 교체로 팔린 것과 그 밖의 것을 나눠 본다
  wide:  산 종목만이 아니라 신호 뒤 120거래일 안의 종목 전체에서, 그리고 전략에 쓴 적이 없는 코스피에서도 같은지
실행: python research/weak_profit.py often | after | back | wide   (동시에 돌려도 된다)
채택 기준(돌리기 전에 정했다): 가뭄 때 이익 난 종목을 그대로 든 수익이 0보다 뚜렷하게(오차의 2배 넘게) 작고 코스피에서도 0보다 작아야 하며, 계좌 비교(idea_profit.py)가 compare.py의 기준을 신호 전부와 30% 놓침 양쪽에서 통과해야 한다.
결과(2026-12-30): 규칙에 그런 빈틈은 있지만 손해가 아니다. 고치지 않는다.
  often: 새 신호가 5거래일 넘게 끊긴 날은 14년에 44일(1%)뿐이다. 가뭄 5일째부터가 보유일의 1.2%이고, 그때 20% 이상 이익인 종목은 거의 없다(대개 시장이 크게 떨어진 뒤라 손실 중이다)
  after: 신호가 있을 때 20% 이상 오른 종목은 그 뒤 20거래일에 2.0%(오차 0.9)를 더 벌었다. 가뭄 때는 -0.9%(다음 신호까지, 오차 0.9)로 0과 뚜렷이 다르지 않다
  back:  한때 20~40% 오른 거래는 고점 평균 27.6%에서 19.8%에 팔았고, 40~80%는 52.9%에서 42.2%, 80%를 넘은 것은 154.8%에서 136.7%에 팔았다
  wide:  신호 뒤 120일 안의 종목 전체는 가뭄 때 오히려 0보다 크다(코스닥 +3%, 코스피 +1~2%)
  계좌:  열한 가지 모두 탈락(idea_profit.py)"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _root
import compare as K
import final_strategy3 as F
_skip = os.environ.get("COMPARE_SKIP")                               # weak_points는 불러올 때 이 값을 0으로 바꾼다. idea_profit의 비교가 바뀌지 않게 되돌린다
from weak_points import cut, names, table
os.environ.pop("COMPARE_SKIP") if _skip is None else os.environ.update(COMPARE_SKIP=_skip)

N, GAIN = 60, (0, 10, 20, 40)


def dry(D):
    """[날짜] 살 수 있는 새 신호가 며칠째 없는지. 신호가 나온 날은 0."""
    if not hasattr(D, "dry"):
        t, j, r = F.candidates(D); t = t[(r >= F.LOW) & (D.rawclose[t, j] >= F.FLOOR)]; on = np.zeros(D.T, bool); on[t] = True; i = np.arange(D.T); D.dry = i - np.maximum.accumulate(np.where(on, i, 0)); D.sig = on
    return D.dry


def ahead(D):
    """다음 날 종가부터 5, 20거래일 뒤와 '다음 신호가 나온 다음 날 종가'까지의 수익률(%). 가격이 끊긴 종목은 마지막 종가로 센다."""
    dry(D); C = pd.DataFrame(D.aclose).ffill().to_numpy(); T, o = D.T, {}
    nxt = np.where(D.sig, np.arange(T), T); nxt = np.minimum.accumulate(nxt[::-1])[::-1]; nxt = np.append(nxt[1:], T)              # t 다음에 처음 신호가 나오는 날
    for n, e in (("5일", np.arange(T) + 6), ("20일", np.arange(T) + 21), ("다음 신호까지", nxt + 1)): x = np.full(C.shape, np.nan); w = e < T; x[w] = (C[e[w]] / C[np.arange(T)[w] + 1] - 1) * 100; o[n] = x
    return o


def one(k): return K.run(K.BASE, "전체", k)[1].assign(k=k)


def days_held():
    """흔든 계좌 60개의 보유일. 같은 날 같은 매수는 묶고 계좌 수를 무게로 쓴다."""
    D = F.Data(); tags = K.ready(D, {K.BASE: {}})
    with ProcessPoolExecutor(6, initializer=K.init, initargs=("idea_example", tags)) as ex: r = pd.concat(ex.map(one, range(N)))
    n = (r.t_out - r.t_in).to_numpy(int); u = pd.DataFrame(dict(t=np.concatenate([np.arange(a, b) for a, b in zip(r.t_in.astype(int), r.t_out.astype(int))]), j=np.repeat(r.j.to_numpy(int), n), s=np.repeat(r.t_in.to_numpy(int), n))).value_counts().reset_index(name="w"); return D, u.t.to_numpy(), u.j.to_numpy(), u.s.to_numpy(), u.w.to_numpy(float)


def often():
    D = F.Data(); d = dry(D); a = D.day("2013-01-10"); x = d[a:]; ix = D.dates[a:]; k = D.index["KOSDAQ"].reindex(D.dates).ffill().to_numpy(); m = np.append(k[1:] / k[:-1] - 1, np.nan)[a:] * 100
    run = pd.Series(x).groupby((x == 0).cumsum()).max(); print("거래일", len(x), "| 신호 없는 날", f"{(x > 0).mean() * 100:.0f}%", "| 3일째부터", f"{(x >= 3).mean() * 100:.0f}%", "| 5일째부터", f"{(x >= 5).mean() * 100:.0f}%", "| 10일째부터", f"{(x >= 10).mean() * 100:.1f}%")
    print("5일 넘게 이어진 가뭄", (run >= 5).sum(), "번, 10일 넘게", (run >= 10).sum(), "번, 가장 긴 것", run.max(), "일"); print("다음 날 코스닥 평균(%):", {n: round(float(np.nanmean(m[w])), 3) for n, w in (("가뭄 0~2일", x < 3), ("3~4일", (x >= 3) & (x < 5)), ("5일부터", x >= 5))})
    print(pd.DataFrame({"5일째부터(일)": pd.Series(x >= 5).groupby(ix.year).sum(), "가장 긴 가뭄": pd.Series(x).groupby(ix.year).max()}).T.to_string())


def after():
    D, t, j, s, w = days_held(); d = dry(D)[t]; g = (D.aclose[t, j] / D.aclose[s, j] - 1) * 100; X = ahead(D); print("보유일 가운데 가뭄 5일째부터:", f"{w[d >= 5].sum() / w.sum() * 100:.1f}%", "| 그 가운데 이익 20% 이상:", f"{w[(d >= 5) & (g >= 20)].sum() / w.sum() * 100:.1f}%(전체 보유일의 몫)")
    for h in X:
        for n, q in (("가뭄 0~2일", d < 3), ("가뭄 3~4일", (d >= 3) & (d < 5)), ("가뭄 5일부터", d >= 5)): table(D, t[q], w[q], X[h][t[q], j[q]], cut(g[q], GAIN), names(GAIN), f"{n}, 산 뒤 손익(%)별 {h} 수익률(%)")


def back():
    D = F.Data(); tags = K.ready(D, {K.BASE: {}})
    with ProcessPoolExecutor(4, initializer=K.init, initargs=("idea_example", tags)) as ex: r = pd.concat(ex.map(one, range(N)))
    r = r[r.closed.astype(bool)]; u = r.groupby(["j", "t_in", "t_out"]).size().reset_index(name="w"); a, b, j = (u[c].to_numpy(int) for c in ("t_in", "t_out", "j")); C = pd.DataFrame(D.aclose).ffill().to_numpy()
    u["고점"] = [(C[x:y + 1, i].max() / C[x, i] - 1) * 100 for x, y, i in zip(a, b, j)]; u["끝"] = (C[b, j] / C[a, j] - 1) * 100; u["이후20"] = [(C[min(y + 20, D.T - 1), i] / C[y, i] - 1) * 100 for y, i in zip(b, j)]; u["묶음"] = pd.cut(u.고점, [-1, 10, 20, 40, 80, 9e9], labels=["~10%", "10~20%", "20~40%", "40~80%", "80%~"], right=False)
    g = u.groupby("묶음", observed=True); m = lambda c: g.apply(lambda x: np.average(x[c], weights=x.w)); print(pd.DataFrame({"거래의 몫%": g.w.sum() / u.w.sum() * 100, "산 뒤 고점(평균%)": m("고점"), "판 때(평균%)": m("끝"), "손실로 끝난 것%": g.apply(lambda x: x.w[x.끝 < 0].sum() / x.w.sum() * 100), "판 뒤 20일(평균%)": m("이후20")}).round(1).to_string())


def wide():
    D = F.Data(); d = dry(D); X = ahead(D); ok = D.universe(min_value=3e8, min_price=1000); a = D.day("2013-01-10"); up = D.aclose > D.ma250 + 1.65 * D.sd250
    f = ok & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043); f[1:] &= up[1:] & (D.aclose <= D.ma250 + 1.65 * D.sd250)[:-1]; f[:a] = False
    for m, mk in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        g = np.full(D.aclose.shape, np.nan)
        for t, j in zip(*np.nonzero(f & mk)):
            if t + 2 < D.T: g[t + 1:t + 121, j] = np.where(np.isnan(g[t + 1:t + 121, j]) | (t + 1 > 0), D.aclose[t + 1:t + 121, j] / D.aclose[t + 1, j] - 1, 0) * 100
        t, j = np.nonzero(np.isfinite(g) & np.isfinite(D.aopen))
        for h in ("다음 신호까지", "20일"):
            for n, q in (("가뭄 0~4일", d[t] < 5), ("가뭄 5일부터", d[t] >= 5)): table(D, t[q], np.ones(q.sum()), X[h][t[q], j[q]], cut(g[t[q], j[q]], GAIN), names(GAIN), f"{m} 신호 뒤 120일 안의 종목, {n}, 산 뒤 손익(%)별 {h} 수익률(%)")


if __name__ == "__main__": os.environ["COMPARE_SKIP"] = "0"; pd.set_option("display.width", 220); globals()[sys.argv[1]]()      # 신호를 모두 보는 계좌로 잰다. 다른 파일이 불러올 때는 바꾸지 않는다
