"""규칙이 어디서 돈을 잃는지 찾는다. 규칙은 바꾸지 않고 재기만 한다. 250일선 규칙을 넣기 전(2026-12-30 오전)의 규칙으로 잰다.
실행: python research/weak_points.py make   숫자를 흔든 계좌 60개(신호를 모두 봄)의 거래와 자산을 캐시에 둔다. 먼저 한 번
      python research/weak_points.py fall | hold | buy | swap | broken | wide | points | quiet | again   (동시에 돌려도 된다)
fall: 크게 잃은 구간과 그때의 시장, 보유 종목 | hold: 어떤 상태의 보유 종목이 그 뒤 시장보다 못했는지(팔았어야 할 종목) | buy, broken: 어떤 신호를 샀을 때 못했는지 | swap: 어떤 교체가 헛수고였는지
wide: 같은 약점이 신호 전체와 코스피에서도 보이는지
초과수익은 다음 날 종가부터 재고, 거래 대상(20일 평균 거래대금 3억 원 이상, 1,000원 이상) 코스닥 종목의 평균과 견준다. ±는 달마다 묶어 잰 오차다.
결과(2026-12-30, 자료는 2026-12-07까지)
  고친 것: 돌파가 실패해 250일선 아래로 내려간 종목을 계속 들고 있었다(보유일의 11%). 신호 뒤 60일 안의 코스닥 종목에서 점수가 같아도 250일선 아래면 20거래일에 1.8%(오차 0.4) 덜 번다. 코스피에서도 0.9%(오차 0.3)다. -> 이런 종목에는 교체 점수 차이 20점을 요구하지 않는다(final_strategy3.py의 fail). 보유일의 비율이 6.8%로 준다.
          줄어든 보유일로 어림한 개선은 연 0.5~1%p다. 계좌 비교의 +2.4/+1.8%p(2019-26/2022-26)는 우연이 보탠 값으로 본다.
  고치지 않은 것: 60일 변동성이 1.5%보다 작은 종목은 코스닥 신호에서 초과수익이 0에 가깝지만 코스피에서는 그렇지 않고, 계좌에서는 시장 안 순위로 바꾸면 2013-18년이 1.6~4.6%p 나빠진다(idea_quiet.py).
          산 지 5일 안에 다시 바꾼 교체는 비용을 못 건지지만, 막아도 나아진 폭이 1%p 안쪽이다(idea_weak.py).
  우연의 폭: 뜻이 없는 규칙 20개를 넣어도 계좌 60개 평균이 표준편차로 연 1.5~2%p 움직이고, 무작위로 뺀 10개 가운데 3개가 compare.py의 '볼 만함'에 든다(idea_weak_luck.py). 계좌 수익률만으로 고르지 않고 신호 전체와 코스피에서도 같은지 본다.
  again: 40점 규칙은 두 시장 모두 점수가 낮은 신호가 덜 벌어 근거가 있다. 닷새 규칙은 점수가 없는 종목이 있는 종목보다 덜 벌지 않아(0.9% 대 0.8%) 수익의 근거는 약하다. 거래가 마른 종목을 정리한다는 뜻으로 둔다."""
import _root
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

os.environ["COMPARE_SKIP"] = "0"
import compare as K
import final_strategy3 as F
from build_cache import CACHE

warnings.filterwarnings("ignore"); N = 60; PER = {"13-18": (2013, 2019), "19-26": (2019, 2027), "22-26": (2022, 2027)}; OUT = CACHE / "weak_trades.parquet", CACHE / "weak_equity.parquet"


def one(k): e, r = K.run("옛 규칙", "전체", k); return r.assign(k=k), e.rename(k)                 # 250일선 규칙을 넣기 전의 규칙


def make():
    D = F.Data(); import idea_quiet; tags = K.ready(D, {K.BASE: {}, "옛 규칙": idea_quiet.IDEAS["옛 규칙"]})
    with ProcessPoolExecutor(12, initializer=K.init, initargs=("idea_quiet", tags)) as ex: r, e = zip(*ex.map(one, range(N)))
    pd.concat(r).to_parquet(OUT[0]); pd.concat(e, axis=1).to_parquet(OUT[1]); print(len(pd.concat(r)) / N, "건씩")


def ahead(D, h):
    """[날짜, 종목] 다음 날 종가부터 h거래일의 초과수익(%). 뒤의 자료가 모자라면 비운다."""
    C = pd.DataFrame(D.aclose).ffill().to_numpy(); U = D.universe(min_value=3e8, min_price=1000) & D.kosdaq; x = np.full(C.shape, np.nan); x[:D.T - h - 1] = C[h + 1:] / C[1:D.T - h] - 1
    return (x - np.nanmean(np.where(U, x, np.nan), 1)[:, None]) * 100


def table(D, t, w, x, q, names, title):
    """묶음마다 비중, 기간별 초과수익과 오차. w: 무게(몇 계좌에서 나왔나)."""
    y = D.dates.year.to_numpy()[t]; m = (y * 12 + D.dates.month.to_numpy()[t]); o = []
    for i, n in enumerate(names):
        g = (q == i) & np.isfinite(x); s = dict(구분=n, 비중=w[q == i].sum() / w[q >= 0].sum() * 100)
        for p, (a, b) in ({"전체": (2013, 2027)} | PER).items():
            z = g & (y >= a) & (y < b)
            if z.sum() < 30: s[p] = np.nan; continue
            u = pd.DataFrame(dict(m=m[z], wx=w[z] * x[z], w=w[z])).groupby("m").sum(); v = u.wx.sum() / u.w.sum(); s[p] = v
            if p == "전체": s["±"] = ((u.wx - v * u.w) ** 2).sum() ** .5 / u.w.sum()
        o.append(s)
    print(f"\n[{title}]\n" + pd.DataFrame(o).round(1).to_string(index=False))


def cut(v, edges): return np.where(np.isfinite(v), np.digitize(v, edges), -1)
def names(e, f="{:g}"): e = [f.format(x) for x in e]; return [f"~{e[0]}", *[f"{a}~{b}" for a, b in zip(e, e[1:])], f"{e[-1]}~"]


def state(D):
    C = pd.DataFrame(D.aclose).ffill(); r = C.pct_change(fill_method=None); c = C.to_numpy(); V = pd.DataFrame(D.value)
    k = D.index["KOSDAQ"].ffill(); kd = (k / k.rolling(60).mean() - 1).to_numpy()[:, None] * 100
    return dict(c=c, z=(c - D.ma250) / D.sd250, up5=(c / C.shift(5).to_numpy() - 1) * 100, up20=(c / C.shift(20).to_numpy() - 1) * 100, up120=(c / C.shift(120).to_numpy() - 1) * 100, day=r.to_numpy() * 100, vol=r.rolling(60, min_periods=40).std().to_numpy() * 100, act=V.rolling(5).mean().to_numpy() / V.rolling(60).mean().to_numpy(), val=D.val20 / 1e8, cap=D.mcap / 1e8, turn=D.val20 / D.mcap * 100, kd=np.broadcast_to(kd, c.shape))


def hold(h=20):
    D = F.Data(); r = pd.read_parquet(OUT[0]); X = state(D); H = np.load(next(CACHE.glob("compare_base*_5.npy")), mmap_mode="r"); A = F.absent(D)
    n = (r.t_out - r.t_in).to_numpy(); j = np.repeat(r.j.to_numpy(), n); s = np.repeat(r.t_in.to_numpy(), n); t = np.concatenate([np.arange(a, b) for a, b in zip(r.t_in, r.t_out)])
    u = pd.DataFrame(dict(t=t, j=j, s=s)).value_counts().reset_index(name="w"); t, j, s, w = (u[c].to_numpy() for c in ("t", "j", "s", "w")); w = w.astype(float); x = ahead(D, h)[t, j]; c = X["c"]
    P = c.copy(); peak = np.array([P[a:b + 1, i].max() for a, b, i in zip(s, t, j)]); pnl = (c[t, j] / c[s, j] - 1) * 100; dd = (c[t, j] / peak - 1) * 100; sc = np.where(A[t, j] > 0, np.nan, H[t, j] * 100)
    T = lambda v, e, title: table(D, t, w, x, cut(v, e), names(e), f"{title}, 그 뒤 {h}거래일 초과수익(%)")
    T(sc, (10, 20, 30, 40, 60, 80, 90), "보유 종목의 점수(5일 평균, 점수 있는 날)"); T(pnl, (-30, -20, -10, 0, 10, 30, 60), "산 뒤 손익(%)"); T(dd, (-40, -30, -20, -10, -5), "산 뒤 고점에서 내려온 정도(%)"); T(t - s, (5, 10, 20, 40, 60, 120), "산 지 며칠")
    T(X["z"][t, j], (-1, 0, 1, 1.65, 2.5, 3.5), "250일 밴드에서의 자리(σ)"); T(X["up20"][t, j], (-20, -10, 0, 10, 20, 40), "최근 20일 수익률(%)"); T(X["act"][t, j], (.3, .5, .8, 1.2, 2), "5일 거래대금 ÷ 60일 거래대금"); T(X["vol"][t, j], (2, 2.5, 3, 4, 5), "60일 변동성(하루 %)"); T(X["kd"][t, j], (-10, -5, 0, 5), "코스닥이 60일선에서 떨어진 정도(%)")
    lose = np.where(np.isfinite(sc), (sc < 40) * 1 + (pnl < 0) * 2, -1); table(D, t, w, x, lose, ["40점 이상, 이익", "40점 미만, 이익", "40점 이상, 손실", "40점 미만, 손실"], "점수와 손익을 함께")


def buy():
    D = F.Data(); r = pd.read_parquet(OUT[0]); X = state(D); u = r.groupby(["t_sig", "j"]).agg(w=("k", "size"), rank=("rank", "mean"), g=("px_out", "sum"), p=("px_in", "sum")).reset_index(); t, j, w = u.t_sig.to_numpy(), u.j.to_numpy(), u.w.to_numpy(float); c = X["c"]
    print("산 종목", len(u), "가지"); sig = np.bincount(F.candidates(D)[0], minlength=D.T); gap = np.full(c.shape, np.nan); gap[:-1] = (c[1:] / c[:-1] - 1) * 100; op = np.full(c.shape, np.nan); op[:-1] = (D.aopen[1:] / c[:-1] - 1) * 100
    for h in (40,):
        x = ahead(D, h)[t, j]; T = lambda v, e, title: table(D, t, w, x, cut(v, e), names(e), f"{title}, 산 뒤 {h}거래일 초과수익(%)")
        T(u["rank"].to_numpy() * 100, (50, 60, 70, 80, 90, 95), "살 때 점수"); T(X["day"][t, j], (1, 3, 5, 10, 15), "신호일 상승률(%)"); T(gap[t, j], (-3, -1, 0, 1, 3, 6), "신호일 종가에서 사는 종가까지(%)"); T(X["up5"][t, j], (3, 7, 12, 20), "최근 5일 수익률(%)"); T(X["up20"][t, j], (0, 5, 10, 20, 30), "최근 20일 수익률(%)"); T(X["up120"][t, j], (0, 10, 20, 40), "최근 120일 수익률(%)")
        T(X["vol"][t, j], (1.5, 2, 2.5, 3, 4), "60일 변동성(하루 %)"); T(X["val"][t, j], (5, 10, 20, 50), "20일 평균 거래대금(억 원)"); T(X["cap"][t, j], (500, 1000, 2000, 5000), "시가총액(억 원)"); T(X["act"][t, j], (1, 2, 3, 5), "5일 거래대금 ÷ 60일 거래대금"); T(sig[t], (2, 4, 7, 12, 20), "그날 매수 신호의 수"); T(X["kd"][t, j], (-10, -5, 0, 3, 6), "코스닥이 60일선에서 떨어진 정도(%)"); T(D.rawclose[t, j], (2000, 5000, 10000, 30000), "주가(원)")


def swap():
    """교체가 값을 했는지: 판 종목과 산 종목의 그 뒤 수익률 차이(산 것 - 판 것, 비용 전). 교체 한 번의 비용은 약 0.6~0.7%다."""
    D = F.Data(); r = pd.read_parquet(OUT[0]); X = state(D); c = X["c"]; v = r[(r.new >= 0) & r.closed.astype(bool)]; b = r[["k", "j", "t_in", "rank"]].rename(columns=dict(j="new", t_in="t_out", rank="nr")); v = v.merge(b, on=["k", "new", "t_out"]); u = v.groupby(["t_out", "j", "new", "t_in"]).agg(w=("k", "size"), h=("score", "mean"), n=("nr", "mean")).reset_index()
    t, o, n, w = u.t_out.to_numpy(), u.j.to_numpy(), u.new.to_numpy().astype(int), u.w.to_numpy(float); up = (c > D.ma250 + 1.65 * D.sd250); none = F.absent(D)[t - 1, o] > 0; print("교체", len(u), "가지, 계좌마다", round(len(v) / N), "건")
    for h in (20, 40):
        m = np.minimum(t + h, D.T - 1); x = np.where(t + h < D.T, (c[m, n] / c[t, n] - c[m, o] / c[t, o]) * 100, np.nan); T = lambda q, e, title: table(D, t, w, x, cut(q, e), names(e), f"{title}, 교체 뒤 {h}거래일 차이(%)"); G = lambda q, a, title: table(D, t, w, x, q.astype(int), a, f"{title}, 교체 뒤 {h}거래일 차이(%)")
        G(np.zeros(len(t)), ["모든 교체"], "전체"); T((u.n - u.h).to_numpy() * 100, (25, 30, 40, 50), "점수 차이"); T(np.where(none, np.nan, u.h) * 100, (40, 50, 60, 70), "판 종목의 점수(있는 것만)"); T(u.n.to_numpy() * 100, (80, 90, 95), "산 종목의 점수"); T(t - u.t_in.to_numpy(), (3, 6, 11, 21, 41, 81), "판 종목을 들고 있던 날")
        T((c[t - 1, o] / c[u.t_in, o] - 1) * 100, (-20, -10, 0, 10, 30), "판 종목의 손익(%)"); G(np.where(none, 2, c[t - 1, o] < D.ma250[t - 1, o]), ["판 종목이 250일선 위", "판 종목이 250일선 아래", "판 종목에 점수 없음"], "판 종목의 자리"); G(np.where(up[t - 1, o], 1, 0), ["상단선 아래", "상단선 위"], "판 종목이 상단선 위인지"); G(np.where(up[t, n], 1, 0), ["사는 날 상단선 아래로 되밀림", "상단선 위 유지"], "산 종목")


def broken():
    """사는 날 종가가 상단선 아래로 되밀린 종목, 되풀이 신호, 다시 산 종목."""
    D = F.Data(); r = pd.read_parquet(OUT[0]).sort_values(["k", "j", "t_in"]); r["back"] = r.t_in - r.groupby(["k", "j"]).t_out.shift(1); X = state(D); c = X["c"]; r["back"] = r.back.fillna(9999); u = r.groupby(["t_sig", "j"]).agg(w=("k", "size"), back=("back", "median")).reset_index(); t, j, w = u.t_sig.to_numpy(), u.j.to_numpy(), u.w.to_numpy(float); z1 = np.full(c.shape, np.nan); z1[:-1] = X["z"][1:]
    st, sj, _ = F.candidates(D); s = np.zeros(c.shape); s[st, sj] = 1; q = np.cumsum(s, 0); many = q[t, j] - q[np.maximum(t - 60, 0), j]; vol = X["vol"][t, j]; g = (np.roll(c, -1, 0) / c - 1)[t, j] * 100
    for h in (20, 40): x = ahead(D, h)[t, j]; T = lambda v, e, title: table(D, t, w, x, cut(v, e), names(e), f"{title}, 산 뒤 {h}거래일 초과수익(%)"); T(z1[t, j], (1, 1.35, 1.65, 2, 2.5), "사는 날 종가의 자리(σ)"); T(many, (2, 3, 4), "최근 60일의 신호 횟수"); T(u.back.to_numpy(), (10, 30, 100, 9000), "같은 종목을 판 뒤 며칠 만에 다시 샀나(마지막은 처음 산 종목)"); T(vol, (1, 1.25, 1.5, 1.75, 2), "60일 변동성"); T(g / vol, (-2, -1, 0, 1, 2), "사는 날 등락 ÷ 변동성")


def wide():
    """산 종목만이 아니라 매수 신호 전체에서, 그리고 전략에 쓴 적이 없는 코스피에서도 같은 약점이 보이는지. 초과수익은 같은 시장의 거래 대상 평균과 견준다."""
    D = F.Data(); X = state(D); c = X["c"]; R = np.load(next(CACHE.glob("compare_base*_0.npy")), mmap_mode="r"); H = np.load(next(CACHE.glob("compare_base*_5.npy")), mmap_mode="r"); A = F.absent(D); ok = D.universe(min_value=3e8, min_price=1000); a = D.day("2013-01-10"); up = D.aclose > D.ma250 + 1.65 * D.sd250
    f = ok & (c / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043); f[1:] &= up[1:] & (D.aclose <= D.ma250 + 1.65 * D.sd250)[:-1]; f[:a] = False; h = 20; raw = np.full(c.shape, np.nan); raw[:D.T - h - 1] = c[h + 1:] / c[1:D.T - h] - 1
    for m, mk in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        x = (raw - np.nanmean(np.where(ok & mk, raw, np.nan), 1)[:, None]) * 100; t, j = np.nonzero(f & mk); w = np.isfinite(R[t, j]); t, j = t[w], j[w]; s = R[t, j]
        for lo in (.4, .7): q = s >= lo; e = (1, 1.25, 1.5, 1.75, 2, 2.5); table(D, t[q], np.ones(q.sum()), x[t[q], j[q]], cut(X["vol"][t[q], j[q]], e), names(e), f"{m} 신호 {q.sum()}건({lo * 100:.0f}점 이상), 60일 변동성별 {h}거래일 초과수익(%)")
        live = np.zeros(c.shape, bool)
        for u, i in zip(t, j): live[u + 1:u + 61, i] = True                                   # 신호 뒤 60거래일 안
        d, i = np.nonzero(live & (A == 0) & np.isfinite(D.aopen)); g = H[d, i]; z = X["z"][d, i]
        for lo, hi in ((.4, 1.01), (.7, 1.01)): q = (g >= lo) & (g < hi); e = (-1, 0, 1, 1.65); table(D, d[q], np.ones(q.sum()), x[d[q], i[q]], cut(z[q], e), ["-1σ 아래", "-1σ~250일선", "250일선~1σ", "1~1.65σ", "상단선 위"], f"{m}, 신호 뒤 60일 안에 있고 점수 {lo * 100:.0f}점 이상인 종목의 자리별 {h}거래일 초과수익(%)")


def quiet():
    """변동성이 작은 종목의 부진이 어디서 오는지. 밴드 폭(조금만 올라도 신호가 나는지), 재는 기간, 절대값과 순위를 바꿔 본다. 40점 이상 신호 전체, 두 시장."""
    D = F.Data(); X = state(D); c = X["c"]; r = pd.DataFrame(c).pct_change(fill_method=None); R = np.load(next(CACHE.glob("compare_base*_0.npy")), mmap_mode="r"); ok = D.universe(min_value=3e8, min_price=1000); up = D.aclose > D.ma250 + 1.65 * D.sd250; h = 20; raw = np.full(c.shape, np.nan); raw[:-h - 1] = c[h + 1:] / c[1:-h] - 1
    f = ok & (c / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043) & np.isfinite(R) & (R >= .4); f[1:] &= up[1:] & (D.aclose <= D.ma250 + 1.65 * D.sd250)[:-1]; f[:D.day("2013-01-10")] = False; V = {n: r.rolling(n, min_periods=n * 2 // 3).std().to_numpy() * 100 for n in (20, 120)} | {60: X["vol"]}
    for m, mk in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        x = (raw - np.nanmean(np.where(ok & mk, raw, np.nan), 1)[:, None]) * 100; t, j = np.nonzero(f & mk); T = lambda v, e, title: table(D, t, np.ones(len(t)), x[t, j], cut(v, e), names(e), f"{m} {title}, {h}거래일 초과수익(%)"); pc = lambda M: pd.DataFrame(np.where(ok & mk, M, np.nan)).rank(axis=1, pct=True).to_numpy()[t, j] * 100
        T(pc(V[60]), (5, 10, 15, 20, 30, 50), "60일 변동성의 시장 안 순위(하위 %)"); T(V[120][t, j], (1.25, 1.5, 1.75, 2, 2.5), "120일 변동성"); T(V[20][t, j], (1, 1.25, 1.5, 1.75, 2, 2.5), "20일 변동성"); T((1.65 * D.sd250 / D.ma250)[t, j] * 100, (4, 6, 8, 10, 14, 18), "상단선이 250일선보다 몇 % 위인지"); T((c / D.ma250 - 1)[t, j] * 100, (6, 8, 10, 13, 17, 21), "신호일 종가가 250일선보다 몇 % 위인지")
        if m == "코스닥":
            q = V[60][t, j] < 1.5; w = (1.65 * D.sd250 / D.ma250)[t, j] * 100 < 8; table(D, t, np.ones(len(t)), x[t, j], q * 1 + w * 2, ["둘 다 아님", "조용함만", "밴드 좁음만", "조용하고 좁음"], "조용함과 밴드 폭"); print(pd.Series(D.names[j[q]]).value_counts().head(40).to_dict()); print(pd.Series(D.dates[t[q]].year).value_counts().sort_index().to_dict(), "해마다 조용한 신호 수")


def again():
    """같은 날 먼저 넣은 두 규칙(점수 40점 미만은 사지 않음, 점수가 닷새 내내 없으면 매도)의 근거를 계좌가 아니라 신호 전체와 코스피에서 다시 본다."""
    D = F.Data(); X = state(D); c = X["c"]; R = np.load(next(CACHE.glob("compare_base*_0.npy")), mmap_mode="r"); A = F.absent(D); ok = D.universe(min_value=3e8, min_price=1000); up = D.aclose > D.ma250 + 1.65 * D.sd250; f = ok & (c / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043) & np.isfinite(R); f[1:] &= up[1:] & (D.aclose <= D.ma250 + 1.65 * D.sd250)[:-1]; f[:D.day("2013-01-10")] = False
    for m, mk in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        t, j = np.nonzero(f & mk)
        for h in (20, 40):
            raw = np.full(c.shape, np.nan); raw[:-h - 1] = c[h + 1:] / c[1:-h] - 1; x = (raw - np.nanmean(np.where(ok & mk, raw, np.nan), 1)[:, None]) * 100; e = (20, 40, 60, 80); table(D, t, np.ones(len(t)), x[t, j], cut(R[t, j] * 100, e), names(e), f"{m} 신호의 점수, {h}거래일 초과수익(%)")
        live = np.zeros(c.shape, bool)
        for u, i in zip(t[R[t, j] >= .4], j[R[t, j] >= .4]): live[u + 1:u + 121, i] = True
        d, i = np.nonzero(live & np.isfinite(D.aopen)); raw = np.full(c.shape, np.nan); raw[:-21] = c[21:] / c[1:-20] - 1; x = (raw - np.nanmean(np.where(ok & mk, raw, np.nan), 1)[:, None]) * 100; e = (1, 5, 10, 20); table(D, d, np.ones(len(d)), x[d, i], cut(A[d, i].astype(float), e), ["점수 있음", "1~4일째 없음", "5~9일째", "10~19일째", "20일 넘게"], f"{m}, 신호 뒤 120일 안의 종목, 점수가 없는 날수별 20거래일 초과수익(%)")


def points():
    """250일선 아래로 내려간 것이 점수 몇 점과 맞먹는지. 신호 뒤 60거래일 안의 종목에서 20거래일 초과수익 = a + b × 점수 + c × (250일선 아래)로 재고 -c/b를 점수로 본다. 오차는 달을 통째로 다시 뽑아 잰다."""
    D = F.Data(); X = state(D); c = X["c"]; R = np.load(next(CACHE.glob("compare_base*_0.npy")), mmap_mode="r"); H = np.load(next(CACHE.glob("compare_base*_5.npy")), mmap_mode="r"); A = F.absent(D); ok = D.universe(min_value=3e8, min_price=1000); up = D.aclose > D.ma250 + 1.65 * D.sd250; mon = (D.dates.year * 12 + D.dates.month).to_numpy(); yr = D.dates.year.to_numpy()
    f = ok & (c / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043) & np.isfinite(R) & (R >= .4); f[1:] &= up[1:] & (D.aclose <= D.ma250 + 1.65 * D.sd250)[:-1]; f[:D.day("2013-01-10")] = False; raw = np.full(c.shape, np.nan); raw[:-21] = c[21:] / c[1:-20] - 1; g = np.random.default_rng(1); o = []
    live = np.zeros(c.shape, bool)
    for u, i in zip(*np.nonzero(f)): live[u + 1:u + 61, i] = True
    live &= (A == 0) & np.isfinite(D.aopen) & np.isfinite(raw)
    for m, mk in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq), ("둘 다", D.kosdaq | True)):
        x = np.where(D.kosdaq, raw - np.nanmean(np.where(ok & D.kosdaq, raw, np.nan), 1)[:, None], raw - np.nanmean(np.where(ok & ~D.kosdaq, raw, np.nan), 1)[:, None]) * 100
        for p, (a, b) in ({"전체": (2013, 2027)} | PER).items():
            t, i = np.nonzero(live & mk & ((yr >= a) & (yr < b))[:, None]); Z = np.c_[np.ones(len(t)), H[t, i] * 100, D.aclose[t, i] < D.ma250[t, i]].astype(float); y = x[t, i]; u, k = np.unique(mon[t], return_inverse=True); XX = np.zeros((len(u), 3, 3)); XY = np.zeros((len(u), 3))
            for q in range(len(u)): e = k == q; XX[q] = Z[e].T @ Z[e]; XY[q] = Z[e].T @ y[e]
            w = g.multinomial(len(u), np.ones(len(u)) / len(u), 2000); B = np.linalg.solve(np.einsum("sm,mij->sij", w, XX), np.einsum("sm,mi->si", w, XY)[..., None])[..., 0]; z = np.linalg.solve(XX.sum(0), XY.sum(0)); r = -B[:, 2] / B[:, 1]
            o.append({"시장": m, "기간": p, "표본": len(t), "점수 10점의 값%": z[1] * 10, "±": B[:, 1].std() * 10, "250일선 아래%": z[2], "± ": B[:, 2].std(), "점수로 환산": -z[2] / z[1], "하위25": np.quantile(r, .25), "상위75": np.quantile(r, .75)})
    print(pd.DataFrame(o).round(2).to_string(index=False))


def fall():
    D = F.Data(); r = pd.read_parquet(OUT[0]); E = pd.read_parquet(OUT[1]); e = np.exp(np.log(E).mean(1)); i = e.index; k = D.index["KOSDAQ"].ffill().reindex(i); c = pd.DataFrame(D.aclose).ffill().to_numpy(); o = []; left = e.copy(); sig = np.bincount(F.candidates(D)[0], minlength=D.T); A = F.absent(D); H = np.load(next(CACHE.glob("compare_base*_5.npy")), mmap_mode="r")
    d = e / e.cummax() - 1; seen = np.zeros(len(e), bool)
    for _ in range(8):
        q = d.where(~seen); b = q.idxmin(); a = e[:b].idxmax(); up = e[b:][e[b:] >= e[a]]; z = up.index[0] if len(up) else i[-1]; seen |= (i >= a) & (i <= z); ta, tb = D.day(a), D.day(b)
        v = r[(r.t_in < tb) & (r.t_out > ta)]; s, f = np.maximum(v.t_in, ta), np.minimum(v.t_out, tb); g = c[f, v.j] / c[s, v.j] - 1; old = v.t_in <= ta; n = np.bincount(np.concatenate([np.arange(x, y) for x, y in zip(s, f)]) - ta, minlength=tb - ta) / N
        o.append({"고점": a.date(), "바닥": b.date(), "회복": z.date() if len(up) else "아직", "거래일": tb - ta, "계좌%": d[b] * 100, "코스닥%": (k[b] / k[a] - 1) * 100, "보유 종목 수": n.mean(), "하루 신호": sig[ta:tb].mean(), "종목당 매매": len(v) / N, "들고 있던 종목 평균%": g[old].mean() * 100, "새로 산 종목 평균%": g[~old].mean() * 100, "-20% 넘게 잃은 비율": (g < -.2).mean() * 100})
    print("[크게 잃은 구간 8개]\n" + pd.DataFrame(o).round(1).to_string(index=False)); y = lambda s: s.resample("YE").last().pct_change().fillna(s.resample("YE").last() / s.iloc[0] - 1) * 100
    Q = pd.DataFrame({"전략": y(e), "코스닥": y(k)}).round(1); Q.index = Q.index.year; print(Q.T.to_string()); g = np.log(e).diff(); m = np.log(k).diff(); dn = {n: (g[w].sum() / w.sum() * 100, m[w].sum() / w.sum() * 100, w.mean() * 100) for n, w in {"코스닥 -2% 넘게 내린 날": m < -.02, "-2~-0.5%": (m >= -.02) & (m < -.005), "-0.5~0.5%": m.abs() <= .005, "0.5~2%": (m > .005) & (m <= .02), "2% 넘게 오른 날": m > .02}.items()}; print(pd.DataFrame(dn, index=["전략 하루%", "코스닥 하루%", "날의 비율%"]).round(2).T.to_string())
    x = (r.px_out / r.px_in - 1) * 100; l = r.t_out - r.t_in; big = pd.DataFrame(dict(x=x, l=l, s=r["rank"], h=r.score)); q = pd.cut(x, [-101, -30, -20, -10, 0, 10, 20, 50, 100, 9999]); print("\n[거래의 손익 분포]\n" + big.groupby(q).agg(비율=("x", lambda v: len(v) / len(x) * 100), 합=("x", lambda v: v.sum() / N), 보유일=("l", "mean"), 살때점수=("s", "mean"), 팔때점수=("h", "mean")).round(2).to_string())


if __name__ == "__main__": pd.set_option("display.width", 220); pd.set_option("display.unicode.east_asian_width", True); {"make": make, "fall": fall, "hold": hold, "buy": buy, "swap": swap, "broken": broken, "wide": wide, "points": points, "quiet": quiet, "again": again}[sys.argv[1]]()
