"""매주 10종목(하위 50%면 매도) 전략 점검. 인자: engine | bias | money | money19(2019년 시작). 새로 짠 원화 단위 모의계좌로 ml_account.run을 대조하고, 체결·자금 규모 가정을 시험한다."""
import _root
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_gap as G
from build_cache import CACHE

warnings.filterwarnings("ignore")
COM = .00015


def init():
    G.init(); S, D = A._G["S"], A._G["D"]; vol = np.zeros(S.C.shape); di, ti = {str(x.date()): i for i, x in enumerate(D.dates)}, {t: i for i, t in enumerate(D.tickers)}
    for f in sorted(CACHE.glob("prices_*.parquet")):
        d = pd.read_parquet(f, columns=["trade_date", "ticker", "volume"]); vol[d.trade_date.dt.strftime("%Y-%m-%d").map(di).to_numpy(), d.ticker.map(ti).to_numpy()] = d.volume
    vw = np.where(np.isfinite(S.O) & (vol > 0), D.value / vol * D.aclose / D.rawclose, np.nan); A._G.update(avg=S.O, vwap=vw, open=D.aopen, vol=vol)          # 실제 체결 평균가 = 거래대금 / 거래량


def cagr(e): e = np.atleast_2d(e); return ((e[:, -1] / e[:, 0]) ** (245 / (e.shape[1] - 1)) - 1).mean() * 100


def won(k, seed, money=1e7, cap=None, whole=False, px="avg", names=10, sell=.5, skip=.3, start="2013-01-10", same=False):
    """별도 구현: 원화·주식 수 단위. cap: 한 종목 매수액을 20일 평균 거래대금의 cap배로 제한. whole: 1주 단위 매수. same: 날짜·종목마다 난수를 고정해 조건만 바꿔 비교할 때 쓴다."""
    S, D, R = A._G["S"], A._G["D"], A._G["R"]; P = A._G[px]; W = A._G["wd"][k] if k is not None else np.ones(D.T, bool); g = np.random.default_rng(seed); s0 = D.day(start); cash, bag, hist, share, low = float(money), {}, [float(money)], [], 0.
    for i in range(s0 + 1, D.T):
        t = i - 1; sold = []
        for j in list(bag):
            c = D.aclose[i, j]
            if np.isnan(c):
                z = np.flatnonzero(np.isfinite(D.aclose[:i, j]))[-1]; cash += bag.pop(j) * D.aclose[z, j] * .99 * (1 - COM - D.tax[i]); continue
            if not W[t] or not (np.isnan(R[t, j]) or R[t, j] < sell): continue
            stuck = np.isnan(D.aopen[i, j]) or D.pend[i, j] or (D.ahigh[i, j] == D.alow[i, j] and D.rawopen[i, j] <= D.base[i, j] * (1 - D.lim[i] + .005))
            if stuck: continue
            fee = A._G["tick"][i, j] + .001; cash += bag.pop(j) * P[i, j] * (1 - fee) * (1 - COM - D.tax[i]); sold.append(j)
        room = names - len(bag)
        if W[t] and room > 0:
            cand = np.flatnonzero(np.nan_to_num(R[t]) > .9); cand = cand[np.argsort(-R[t, cand])]; unit = hist[-1] / names; z = g.random(D.aclose.shape[1]) if same else None
            for j in cand:
                if room <= 0 or cash < unit * .2: break
                if j in bag or j in sold or (z[j] if same else g.random()) < skip: continue
                if np.isfinite(D.aopen[i, j]) and D.rawopen[i, j] < D.base[i, j] * (1 + D.lim[i] - .005):
                    spend = min(unit, cash)
                    if cap: spend = min(spend, cap * D.val20[t, j])
                    cost = P[i, j] * (1 + A._G["tick"][i, j] + .001) * (1 + COM); n = spend / cost
                    if whole: f = D.aclose[i, j] / D.rawclose[i, j]; n = np.floor(n * f) / f                          # 원주가 기준 1주 단위
                    if n > 0: bag[j] = n; cash -= n * cost; share.append((n * cost / max(D.value[i, j], 1), i))
                room -= 1
        low = min(low, cash); hist.append(cash + sum(n * D.aclose[i, j] for j, n in bag.items()))
        assert len(bag) <= names
    return np.array(hist), np.array(share), low


def engine(k):
    S, D, R = A._G["S"], A._G["D"], A._G["R"]; e, tr, s0 = A.run(names=10, sell=.5, when=A._G["wd"][k], ticks=1, extra=.001, seeds=3); w = [won(k, q, A.MONEY, A.CAP) for q in range(3)]; out = {"요일": k, "잔고 최대 오차": max(np.abs(x[0] / A.MONEY / e[q] - 1).max() for q, x in enumerate(w)), "현금 최저(원)": min(x[2] for x in w)}
    q, i0, i1, j = tr[:, :4].astype(int).T; d = np.concatenate([np.arange(a + 1, b) for a, b in zip(i0, i1)]); jj = np.repeat(j, i1 - i0 - 1); r = D.aclose[d, jj] / D.aclose[d - 1, jj] - 1; b = np.abs(r) > D.lim[d] + .01; yrs = 3 * (e.shape[1] - 1) / 245
    A0, O, H, L, V = A._G["avg"], D.aopen, D.ahigh, D.alow, A._G["vwap"]; V0 = V[i0, j]; ok = np.isfinite(V[i1, j]); T = lambda x, y: np.nanmean(x / y - 1) * 100
    return out | {"보유일": len(d), "제한폭 초과일": int(b.sum()), "그 기여 %p/년": r[b].sum() / 10 / yrs * 100, "초과 상승 최대": r.max(), "초과 하락 최대": r.min(), "매수: 실제평균가/가정가 %": T(V0, A0[i0, j]), "매도: 실제평균가/가정가 %": T(V[i1, j][ok], A0[i1, j][ok]), "평균가가 고저 밖": int(((V0 > H[i0, j] * 1.002) | (V0 < L[i0, j] * .998)).sum()), "신호일이 체결일보다 늦음": int((i0 >= i1).sum())}


def bias(a):
    kind, k = a; S, D, R = A._G["S"], A._G["D"], A._G["R"]; w = A._G["wd"][k]; kw = dict(names=10, sell=.5, when=w, seeds=6, ticks=1, extra=.001); y = D.day("2019-01-01"); S.O = A._G["avg"]
    if kind.startswith("신호 지연"): n = int(kind[-2]); A._G["z"] = np.vstack([np.full((n, R.shape[1]), np.nan, np.float32), R[:-n]]); kw["score"] = "z"
    if kind == "체결=실제 평균가": S.O = A._G["vwap"]
    if kind == "체결=시가": S.O = A._G["open"]
    if kind.startswith("가짜"): c = np.random.default_rng(100 + k).random(R.shape[1]); A._G["z"] = pd.DataFrame(np.where(np.isfinite(R), c, np.nan)).rank(axis=1, pct=True).to_numpy(np.float32); kw["score"] = "z"
    if kind == "가짜 점수, 비용 없음": tx, cm = D.tax, A.COMMISSION; D.tax, A.COMMISSION = np.zeros(D.T), 0.; kw |= dict(ticks=0, extra=0.)
    e, tr, s0 = A.run(**kw)
    if kind == "가짜 점수, 비용 없음": D.tax, A.COMMISSION = tx, cm
    r = dict(시험=kind, k=k, 전=cagr(e[:, :y - s0]), 후=cagr(e[:, y - 1 - s0:]), 전체=cagr(e), 산술연=(e[:, 1:] / e[:, :-1] - 1).mean() * 24500)
    if kind.startswith("가짜"): r["유니버스평균 산술연"] = np.nanmean(np.where(np.isfinite(R[s0:-1]), D.aclose[s0 + 1:] / D.aclose[s0:-1] - 1, np.nan), axis=1).mean() * 24500
    return r


def money(a):
    m, cap, k = a; D = A._G["D"]; y = D.day("2019-01-01") - D.day("2013-01-10"); w = [won(k, q, m, cap, True) for q in range(2)]; e = np.array([x[0] for x in w]); s = np.vstack([x[1] for x in w])
    return dict(시작자금=f"{m/1e4:,.0f}만", 매수한도="없음" if cap is None else f"거래대금의 {cap*100:.0f}%", k=k, 전=cagr(e[:, :y]), 후=cagr(e[:, y - 1:]), 전체=cagr(e), 최종만원=e[:, -1].mean() / 1e4, 그날거래대금비중중앙=np.median(s[:, 0]) * 100, 비중5초과=(s[:, 0] > .05).mean() * 100, 비중20초과=(s[:, 0] > .2).mean() * 100)


def money19(a):
    m, cap, k = a; w = [won(k, q, m, cap, True, start="2018-12-28") for q in range(3)]; e = np.array([x[0] for x in w]); s = np.vstack([x[1] for x in w]); D = A._G["D"]; z = D.day("2022-01-01") - 1 - D.day("2018-12-28")
    return dict(시작자금=f"{m/1e4:,.0f}만", 매수한도="없음" if cap is None else f"거래대금의 {cap*100:.0f}%", k=k, 연수익=cagr(e), 최종만원=e[:, -1].mean() / 1e4, 누적2022후=(e[:, -1] / e[:, z] - 1).mean() * 100, 비중5초과=(s[:, 0] > .05).mean() * 100)


if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40); m = sys.argv[1]
    todo = dict(engine=range(5), bias=[(n, k) for n in ("기준", "체결=실제 평균가", "체결=시가", "신호 지연 1일", "신호 지연 3일", "가짜 점수", "가짜 점수, 비용 없음") for k in range(5)], money=[(x * 1e4, c, k) for x in (1000, 5000, 20000) for c in (None, .01, .05) for k in (1, 3, 4)], money19=[(x * 1e4, c, k) for x in (1000, 3000, 5000, 10000) for c in (None, .01, .03) for k in range(5)])[m]
    with ProcessPoolExecutor(int(sys.argv[2]), initializer=init) as ex: r = pd.DataFrame(ex.map(dict(engine=engine, bias=bias, money=money, money19=money19)[m], todo))
    if m == "engine": print(r.T.to_string())
    else: o = r.groupby([c for c in ("시험", "시작자금", "매수한도") if c in r], sort=False).mean(numeric_only=True).drop(columns="k"); print(o.round(1).to_string()); o.round(3).to_csv(f"results_ml_audit_{m}.csv", encoding="utf-8-sig")
