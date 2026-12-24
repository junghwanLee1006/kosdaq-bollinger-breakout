"""볼린저밴드(250일, 1.65σ) 상단을 돌파하고 3거래일 연속 그 위에서 마감한 종목을 다음 날 시가에 사는 전략. 인자: days | range | grid 작업수.
days: 보유 기간별 수익률. range: 매수 후 20·60거래일 안의 최고가와 최저가. grid: 익절·손절·보유 한도를 2011~2018년으로 고르고 2019년 이후로 확인."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from engine import COMMISSION, Data
from exit_engine import Trades
from exit_search import met
from final_strategy import K, MAX_GAP, MAX_TURNOVER, MIN_PRICE, MIN_VALUE, SLIP

warnings.filterwarnings("ignore")
START, SPLIT = "2011-01-10", "2019-01-01"
GROUPS = ("코스피", "코스닥", "코스닥+두 조건")
TP, SL, DAYS = (.05, .10, .15, .20, .30, .50, .70, None), (.05, .07, .10, .15, .20, .30, None), (20, 60)


def signal(D, keep=3, group=None):
    """keep: 돌파일을 포함해 상단 위에서 마감해야 하는 연속 거래일 수(1이면 돌파 즉시). 두 조건: 확정 전략의 250일선 이격 27% 미만, 회전율 4.3% 미만."""
    with np.errstate(all="ignore"):
        up = D.ma250 + K * D.sd250; above, below = D.aclose > up, D.aclose <= up; gap, turn = D.aclose / D.ma250 - 1 < MAX_GAP, D.val20 / D.mcap < MAX_TURNOVER
    s = np.zeros_like(above); s[keep:] = below[:-keep]
    for q in range(keep): s[q:] &= above[:len(above) - q]
    s[:keep] = False; s &= D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE)
    if group: s = s & (~D.kosdaq if group == "코스피" else D.kosdaq)
    return s & gap & turn if group == GROUPS[2] else s


def tval(x, month):
    m = pd.Series(x).groupby(month).mean().dropna(); return m.mean() / m.std() * len(m) ** .5


def show_days(o):
    o.round(3).to_csv("results_hold3_days.csv", index=False, encoding="utf-8-sig")
    for k in (3, 1, 4): print(f"== {'돌파 즉시' if k == 1 else f'{k}일 연속 유지'}: 비용 뺀 평균 수익률 %, 승률 %, 같은 시장 평균 대비 %p(비용 전), t"); print(o[o.매수 == k].pivot_table(index=["시장", "기간"], columns="보유", values=["평균", "승률", "시장대비", "t"], sort=False).round(1).to_string())


def stats(what):
    from short_lib import Short
    S = Short(); D = S.D; U = D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE); s0, sp = D.day(START), D.day(SPLIT); out, ext = [], []; rng = np.random.default_rng(0)
    sets = {(k, g): np.nonzero(signal(D, k, g)) for k in (1, 3, 4) for g in GROUPS}
    for h in (3, 5, 10, 20, 40, 60) if what == "days" else ():
        x = np.minimum(np.arange(D.T) + 1 + h, D.T - 1); i1 = np.minimum(np.arange(D.T) + 1, D.T - 1); q = np.where(np.isfinite(S.so[x]), S.so[x], S.last[-1]); g = np.where(S.can_open[i1], q / S.O[i1] - 1, np.nan); base = {m: np.nanmean(np.where(U & w, g, np.nan), 1) for m, w in (("코스피", ~D.kosdaq), ("코스닥", D.kosdaq))}
        for (k, gr), (t, j) in sets.items():
            m = (t >= s0) & (t + 1 + h < D.T); t1, j1 = t[m], j[m]; r = g[t1, j1]; ok = np.isfinite(r); t1, j1, r = t1[ok], j1[ok], r[ok]; d = np.minimum(S.so_i[t1 + 1 + h, j1], D.T - 1); net = (1 + r) * (1 - SLIP) * (1 - COMMISSION - D.tax[d]) / ((1 + SLIP) * (1 + COMMISSION)) - 1; e = r - base[gr[:3]][t1]; mo = D.dates[t1].to_period("M")
            for n, w in (("2011~18", t1 < sp), ("2019~26", t1 >= sp)): out.append(dict(매수=k, 시장=gr, 보유=h, 기간=n, 거래=int(w.sum()), 승률=(net[w] > 0).mean() * 100, 평균=net[w].mean() * 100, 중앙=np.median(net[w]) * 100, 시장대비=e[w].mean() * 100, t=tval(e[w], mo[w])))
    if what == "days": print("신호 수", {f"{g} {k}일": len(v[0]) for (k, g), v in sets.items()}); show_days(pd.DataFrame(out)); return
    for (k, gr), (t, j) in sets.items():
        if k == 4: continue
        m = (t >= s0) & (t + 60 < D.T - 1); t, j = t[m], j[m]; b = S.can_open[t + 1, j]; t, j = t[b], j[b]; mk = ~D.kosdaq if gr == "코스피" else D.kosdaq
        pool = {d: np.flatnonzero(U[d] & mk[d] & S.can_open[d + 1]) for d in np.unique(t)}; ct = np.repeat(t, 3); cj = np.array([pool[d][int(u * len(pool[d]))] for d, u in zip(ct, rng.random(len(ct)))])
        for lab, a, c in ((("돌파 즉시", "3일 유지")[k == 3], t, j), ("같은 날 아무 종목", ct, cj)):
            i = a[:, None] + 1 + np.arange(60); o0 = S.O[a + 1, c][:, None]; hi, lo = S.H[i, c[:, None]] / o0 - 1, S.L[i, c[:, None]] / o0 - 1
            for n in (20, 60):
                H, L = np.nan_to_num(hi[:, :n], nan=-9), np.nan_to_num(lo[:, :n], nan=9); mx, mn, dx, dn = H.max(1) * 100, L.min(1) * 100, H.argmax(1) + 1, L.argmin(1) + 1
                for pn, w in (("2011~18", a < sp), ("2019~26", a >= sp), ("전체", a >= 0)): z = lambda v: v[w]; ext.append(dict(시장=gr, 매수=lab, 창=n, 기간=pn, 수=int(w.sum()), 최고_평균=z(mx).mean(), 최고_25=np.quantile(z(mx), .25), 최고_중앙=np.median(z(mx)), 최고_75=np.quantile(z(mx), .75), 최저_평균=z(mn).mean(), 최저_25=np.quantile(z(mn), .25), 최저_중앙=np.median(z(mn)), 최저_75=np.quantile(z(mn), .75), 최고일_중앙=np.median(z(dx)), 최저일_중앙=np.median(z(dn)), 첫3일이_최고=(z(dx) <= 3).mean() * 100, 마지막3일이_최고=(z(dx) > n - 3).mean() * 100, 저점먼저=(z(dn) < z(dx)).mean() * 100, 도달10=(z(mx) >= 10).mean() * 100, 도달20=(z(mx) >= 20).mean() * 100, 도달30=(z(mx) >= 30).mean() * 100, 하락10=(z(mn) <= -10).mean() * 100, 하락20=(z(mn) <= -20).mean() * 100))
    e = pd.DataFrame(ext).drop_duplicates(["시장", "매수", "창", "기간", "수"]); e.round(2).to_csv("results_hold3_range.csv", index=False, encoding="utf-8-sig"); print("== 매수가 대비 최고가·최저가 %"); print(e[(e.매수 != "돌파 즉시")].round(1).to_string(index=False))


_X = {}


def init():
    D = Data(); _X.update({(k, g): Trades(D, START, signal(D, k, g)) for g in GROUPS for k in (1, 3)})


def curve(X, ex, seeds):
    return np.stack([X.simulate(ex, seed=q) for q in range(seeds)])


def part(X, ex, e):
    """2018년까지와 그 뒤의 계좌 성과(20종목)와 거래 성적."""
    D = X.D; s0, c = D.day(START), D.day(SPLIT); keep, r = X.trade_returns(ex); t = X.t[keep]; h = np.minimum(ex[0][keep], D.T - 1) - X.i[keep]; o = {}
    for n, i, z in (("앞", s0, c), ("뒤", c - 1, D.T)):
        w = (t >= i) & (t < z); o |= {f"{n}_{k}": v for k, v in met(e[:, i - s0:z - s0]).items() if k in ("CAGR", "MDD", "Sharpe")} | {f"{n}_거래": int(w.sum()), f"{n}_평균": r[w].mean() * 100, f"{n}_승률": (r[w] > 0).mean() * 100, f"{n}_보유일": h[w].mean()}
    return o


def job(a):
    k, g, tp, sl, days, seeds = a; X = _X[k, g]; ex = X.exits(tp=tp, sl=sl, days=days); return dict(매수=k, 시장=g, 익절=tp, 손절=sl, 한도=days) | part(X, ex, curve(X, ex, seeds))


def grid(workers):
    with ProcessPoolExecutor(workers, initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, [(3, g, a, b, d, 4) for g in GROUPS for d in DAYS for a in TP for b in SL], chunksize=4))
        ia, ib = r.익절.map(lambda v: len(TP) - 1 if v is None or np.isnan(v) else TP.index(v)), r.손절.map(lambda v: len(SL) - 1 if v is None or np.isnan(v) else SL.index(v))
        r["앞_주변샤프"] = [r[(r.시장 == a.시장) & (r.한도 == a.한도) & (abs(ia - x) <= 1) & (abs(ib - y) <= 1)].앞_Sharpe.mean() for a, x, y in zip(r.itertuples(), ia, ib)]; r.round(3).to_csv("results_hold3_exits.csv", index=False, encoding="utf-8-sig")
        n = lambda v: None if v is None or np.isnan(v) else v; J = []
        for g in GROUPS:
            for d in DAYS: b = r[(r.시장 == g) & (r.한도 == d)].sort_values("앞_주변샤프").iloc[-1]; J.append((3, g, n(b.익절), n(b.손절), d, 20))
            J += [(k, g, None, None, d, 20) for k in (3, 1) for d in (20, 40, 60)]
        f = pd.DataFrame(ex.map(job, J))
    f.round(3).to_csv("results_hold3_final.csv", index=False, encoding="utf-8-sig"); print(f.round(2).to_string(index=False)); D = Data()
    for i in ("KOSPI", "KOSDAQ"): v = D.index[i].ffill().to_numpy()[None]; print(i, {a: {k: round(float(x), 2) for k, x in met(v[:, p:q]).items() if k in ("CAGR", "MDD", "Sharpe")} for a, p, q in (("앞", D.day(START), D.day(SPLIT)), ("뒤", D.day(SPLIT) - 1, D.T))})
    for g in GROUPS: z = r[r.시장 == g]; print(g, "앞·뒤 샤프의 순위 상관", round(z.앞_Sharpe.corr(z.뒤_Sharpe, method="spearman"), 2), "| 뒤 시기에 가장 좋았던 규칙", z.sort_values("뒤_Sharpe").iloc[-1][["익절", "손절", "한도", "앞_Sharpe", "뒤_Sharpe", "뒤_CAGR"]].to_dict())


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 60)
    grid(int(sys.argv[2])) if sys.argv[1] == "grid" else stats(sys.argv[1])
