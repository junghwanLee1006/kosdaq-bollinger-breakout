"""2차 버전의 규칙을 하나씩 바꾸거나 흔들어 본 결과를 계산한다. 규칙을 바꾸는 함수는 final_strategy3.py와 compare.py도 가져다 쓴다. 인자: rules 작업수 | shake 작업수 | signals | accounts 작업수.
rules: 규칙을 하나씩 바꿨을 때의 계좌 성과 -> results/results_final2_rules.csv, signals: 신호 단위의 초과수익, accounts: 계좌 추이와 거래의 성격 -> cache/final2_doc_*.json"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

import final_strategy2 as F
from build_cache import CACHE, RESULTS
from engine import sellable, stats
from final_strategy import HOLD, K, MAX_GAP, MAX_TURNOVER, MIN_PRICE, MIN_VALUE, SLOTS
from ml_account import ranks

warnings.filterwarnings("ignore")
P3 = ("2013-18", "2019-26", "2022-26"); YR = {"2013-18": (2013, 2019), "2019-26": (2019, 2027), "2022-26": (2022, 2027)}; _G = {}


def save(name, o): json.dump(o, open(CACHE / f"final2_doc_{name}.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)


def picks(D, k=K, gap=MAX_GAP, turn=MAX_TURNOVER):
    """상단선 배수와 두 조건을 바꾼 신호. 기본값이면 final_strategy.signal과 같다."""
    with np.errstate(all="ignore"): s = D.signals(k=k, min_value=MIN_VALUE, min_price=MIN_PRICE) & D.kosdaq & (D.aclose / D.ma250 - 1 < gap) & (D.val20 / D.mcap < turn)
    t, j = np.nonzero(s); R = _G["R"]; return t, j, np.where(np.isfinite(R).any(1)[t], np.nan_to_num(R[t, j], nan=.5), np.nan)


# 매도 규칙들. p는 보유 정보(px: 비용을 포함한 매수가) ------------------------------------------------------------------
def stop(x, D, t, j, p): return D.aclose[t, j] <= p["px"] * (1 - x)
def take(x, D, t, j, p): return D.aclose[t, j] >= p["px"] * (1 + x)
def trail(x, D, t, j, p): p["peak"] = max(p.get("peak", 0), D.aclose[t, j]); return D.aclose[t, j] <= p["peak"] * (1 - x)
def band(x, D, t, j, p): return D.aclose[t, j] < D.ma250[t, j] + x * D.sd250[t, j]


def variants():
    L = lambda f, x: dict(leave=partial(f, x)); inf = 9e9
    V = [("기준", "2차 버전", {})]
    V += [("상단선", f"{k:g}σ", dict(S=("k", k))) for k in (1., 1.3, 1.5, 1.8, 2., 2.3)]
    V += [("이격", n, dict(S=("gap", x))) for n, x in (("20%", .2), ("35%", .35), ("조건 없음", inf))] + [("회전율", n, dict(S=("turn", x))) for n, x in (("3%", .03), ("6%", .06), ("조건 없음", inf))] + [("두 조건", "둘 다 없음", dict(S=("both", inf)))]
    V += [("순서", "무작위", dict(ranked=False))] + [("시가 갭", n, dict(gap=x)) for n, x in (("1%", .01), ("2%", .02), ("5%", .05), ("조건 없음", None))] + [("사는 때", "다음 날 시가", dict(entry="시가")), ("사는 때", "다음 날 시가, 갭 조건 없음", dict(entry="시가", gap=None))]
    V += [("보유", f"{h}일", dict(hold=h)) for h in (10, 20, 30, 35, 45, 50, 60, 80, 120)] + [("종목 수", f"{m}종목", dict(slots=m)) for m in (5, 10, 15, 30, 40)] + [("슬리피지", f"{x:.1%}", dict(slip=x)) for x in (0., .001, .003, .005, .01)]
    V += [("손절", f"-{x:.0%}", L(stop, x)) for x in (.1, .15, .2, .3)] + [("익절", f"+{x:.0%}", L(take, x)) for x in (.2, .3, .5)] + [("고점 대비", f"-{x:.0%}", L(trail, x)) for x in (.1, .2, .3)] + [("추세 이탈", "250일선 아래", L(band, 0.)), ("추세 이탈", "250일선 + 0.5σ 아래", L(band, .5))]
    return V


def init(R):
    D = _G["D"] = F.Data(); _G["R"] = R; _G["S"] = {}


def cand(key):
    if key not in _G["S"]: n, x = key or ("k", K); _G["S"][key] = picks(_G["D"], **({"gap": x, "turn": x} if n == "both" else {n: x}))
    return _G["S"][key]


def job(a):
    kind, name, per, seeds, kw = a; kw = dict(kw); S = cand(kw.pop("S", None)); o = []
    for k in seeds:
        e, r = F.account(_G["D"], S, *F.PERIODS[per], skip=.3, seed=k, warm=F.spread(k, kw.get("hold", HOLD)), **kw); q = stats(e); x = r.px_out / r.px_in - 1
        o.append((kind, name, per, q["CAGR"], q["MDD"], q["Sharpe"], len(r) / (len(e) / 5), (x > 0).mean() * 100, x.mean() * 100))
    return o


def model(D): return ranks([np.load(CACHE / f"ml_score_{h}.npy") for h in (5, 10, 20)], np.load(CACHE / "ml_tj.npy"), D.aclose.shape)


def rules(workers):
    J = sorted(((k, n, p, range(s, s + 20), kw) for k, n, kw in variants() for p in P3 for s in range(0, F.SEEDS, 20)), key=lambda a: str(a[4].get("S", "")))
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model(F.Data()),)) as ex: d = pd.DataFrame([x for o in ex.map(job, J) for x in o], columns=["종류", "규칙", "기간", "연수익", "최대하락", "샤프", "주당매수", "승률", "거래평균"])
    g = d.groupby(["종류", "규칙", "기간"]).mean().reindex([(k, n, p) for k, n, _ in variants() for p in P3]); g.round(3).to_csv(RESULTS / "results_final2_rules.csv", encoding="utf-8-sig"); print(g[["연수익", "최대하락", "주당매수"]].unstack("기간").reindex(pd.MultiIndex.from_tuples([(k, n) for k, n, _ in variants()])).round(1).to_string())


def shake_job(k):
    """규칙의 숫자를 함께 조금씩 흔든 계좌 하나. 같은 값을 1차, 1차+순위, 2차에 똑같이 쓴다."""
    g = np.random.default_rng(10 ** 5 + k); q = dict(k=g.uniform(1.5, 1.8), gap=g.uniform(.24, .30), turn=g.uniform(.038, .048)); h = int(g.integers(35, 46)); up = g.uniform(.02, .05); S = picks(_G["D"], **q); o = []
    for n, kw in (("1차", F.V1), ("1차 + 모델 순위순", F.V1 | dict(ranked=True)), ("2차", dict(gap=up)), ("2차, 무작위 순서", dict(gap=up, ranked=False)), ("2차, 갭 조건 없음", dict(gap=None)), ("2차, 시가 매수", dict(gap=up, entry="시가"))):
        for p in P3: e, _ = F.account(_G["D"], S, *F.PERIODS[p], skip=.3, seed=k, hold=h, warm=F.spread(k, h), **kw); z = stats(e); o.append((n, p, k, z["CAGR"], z["MDD"], z["Sharpe"]))
    return o


def shake(workers):
    """확정한 숫자가 우연히 잘 맞은 것인지 보려고, 숫자를 가까운 값으로 흔든 계좌 200개를 돌린다."""
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model(F.Data()),)) as ex: d = pd.DataFrame([x for o in ex.map(shake_job, range(F.SEEDS)) for x in o], columns=["규칙", "기간", "계좌", "연수익", "최대하락", "샤프"])
    w = d.pivot_table(index="계좌", columns=["규칙", "기간"], values="연수익"); r = d.groupby(["규칙", "기간"], sort=False)[["연수익", "최대하락", "샤프"]].mean(); r["1차보다 나은 비율"] = [float((w[k] > w["1차", k[1]]).mean() * 100) for k in r.index]; r["2차가 더 나은 비율"] = [float((w["2차", k[1]] > w[k]).mean() * 100) for k in r.index]; r.round(3).to_csv(RESULTS / "results_final2_shake.csv", encoding="utf-8-sig"); print(r.round(1).to_string())


# 신호 단위 ------------------------------------------------------------------------------------------------------------
def signals():
    """다음 날 종가(또는 시가)에 사서 41번째 거래일 시가에 판 수익률에서, 같은 기간 코스닥 대상 종목 평균을 뺀다. 비용은 빼지 않는다."""
    D = _G["D"] = F.Data(); R = _G["R"] = model(D); C, O, T = D.aclose, D.aopen, D.T; kq = D.kosdaq; U = D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE) & kq; out = {}
    Cf = pd.DataFrame(C).ffill().to_numpy(); sell = np.where(np.isfinite(O), O, Cf); yr, mon = D.dates.year.to_numpy(), (D.dates.year * 12 + D.dates.month).to_numpy()
    def excess(t, j, buy="C", h=HOLD):
        P = C if buy == "C" else O; x = np.full(len(t), np.nan)
        for d in np.unique(t[t + 1 + h < T]):
            u = np.flatnonzero(U[d]); i = t == d; p = P[d + 1]; q = sell[d + 1 + h]; x[i] = q[j[i]] / p[j[i]] - 1 - np.nanmean(q[u] / p[u] - 1)
        x[~np.isfinite(O[np.minimum(t + 1, T - 1), j])] = np.nan; return x
    def by(x, t, w=None):
        w = np.isfinite(x) if w is None else w & np.isfinite(x); return {p: [int((w & (yr[t] >= a) & (yr[t] < b)).sum()), float(np.mean(x[w & (yr[t] >= a) & (yr[t] < b)]) * 100)] for p, (a, b) in YR.items()}
    a0 = D.day("2013-01-01"); L = np.isfinite(D.rawclose) & kq; brk = D.signals(k=K, min_value=0, min_price=0) & kq; day = lambda m: float(m[a0:].sum(1).mean())
    with np.errstate(all="ignore"): g27, tn = C / D.ma250 - 1 < MAX_GAP, D.val20 / D.mcap < MAX_TURNOVER; hi = C > D.ma250 + K * D.sd250
    b2 = D.signals(k=K, min_value=MIN_VALUE, min_price=MIN_PRICE) & kq
    out["깔때기"] = [["코스닥 상장 종목", day(L)], ["보통주, 스팩 제외, 최근 20일 거래정지 없음, 상장 250일 이상", day(D.eligible & kq)], [f"20일 평균 거래대금 3억원 이상, 주가 500원 이상", day(U)], ["종가가 상단선 위", day(U & hi)], ["그중 어제는 상단선 아래였던 종목(돌파)", day(b2)], ["250일선보다 27% 넘게 높지 않음", day(b2 & g27)], ["20일 평균 회전율 4.3% 미만", day(b2 & g27 & tn)]]; out["상단선 위 비율"] = float((U & hi)[a0:].sum() / U[a0:].sum() * 100)
    t, j = np.nonzero(b2); x = excess(t, j); g, q = g27[t, j], tn[t, j]; out["조건별"] = {n: by(x, t, w) for n, w in (("돌파 전체", g | True), ("두 조건 통과", g & q), ("이격 27% 이상이라 뺀 종목", ~g), ("회전율 4.3% 이상이라 뺀 종목", ~q))}
    out["상단선별"] = {f"{k:g}σ": by(excess(*picks(D, k=k)[:2]), picks(D, k=k)[0]) for k in (1., 1.3, 1.5, 1.65, 1.8, 2., 2.3)}
    t, j, r = picks(D); x = excess(t, j); y = excess(t, j, "O"); out["신호 수"] = [int(((yr[t] >= a) & (yr[t] < b)).sum()) for a, b in ((2013, 2027),)][0]; out["순위"] = {f"{int(lo * 100)}~{int(hi_ * 100)}%": by(x, t, (r > lo) & (r <= hi_)) for lo, hi_ in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.))}; nr = ~np.isfinite(R[t, j]); out["순위 없음"] = float(nr[yr[t] >= 2013].mean() * 100)
    m = np.minimum(t + 1, T - 1); gap = O[m, j] / C[t, j] - 1; e = [-1, -.03, -.01, 0, .01, .02, .03, .05, .31]; lab = ["−3% 이하", "−3 ~ −1%", "−1 ~ 0%", "0 ~ 1%", "1 ~ 2%", "2 ~ 3%", "3 ~ 5%", "5% 초과"]
    out["갭"] = {n: dict(종가=by(x, t, (gap > a) & (gap <= b)), 시가=by(y, t, (gap > a) & (gap <= b))) for n, a, b in zip(lab, e, e[1:])}; w = gap > .03; out["갭 비율"] = {p: float(np.mean(w[(yr[t] >= a) & (yr[t] < b)]) * 100) for p, (a, b) in YR.items()}; out["갭 요약"] = {n: dict(종가=by(x, t, v), 시가=by(y, t, v)) for n, v in (("3% 이하", ~w), ("3% 초과", w))}
    # 보유일별 초과수익: 다음 날 종가에 산 뒤 h거래일째 종가까지
    keep = (~w) & np.isfinite(O[m, j]); H = list(range(0, 121, 5)); cur = {p: [] for p in ("2013-18", "2019-26")}
    for h in H:
        z = np.full(len(t), np.nan)
        for d in np.unique(t[t + 1 + h < T]): u = np.flatnonzero(U[d]); i = t == d; z[i] = Cf[d + 1 + h, j[i]] / C[d + 1, j[i]] - 1 - np.nanmean(Cf[d + 1 + h, u] / C[d + 1, u] - 1)
        for p in cur: a, b = YR[p]; v = keep & (yr[t] >= a) & (yr[t] < b) & (t + 121 < T); cur[p].append(float(np.nanmean(z[v]) * 100))
    out["보유일"] = dict(h=H, **cur)
    # 250일선 아래로 처음 내려간 날, 20% 넘게 빠진 날 이후 40일째까지
    k = (t + 1)[:, None] + np.arange(1, HOLD); v = keep & (t + HOLD + 1 < T); k = np.minimum(k, T - 1); path = Cf[k, j[:, None]]; ent = C[m, j]; end = sell[np.minimum(t + 1 + HOLD, T - 1), j]; out["깨진 뒤"] = {}
    for n, hit in (("250일선 아래로 내려감", path < D.ma250[k, j[:, None]]), ("매수가보다 20% 넘게 하락", path < ent[:, None] * .8)):
        any_ = hit.any(1) & v; f = hit.argmax(1); s_ = np.minimum(t + 1 + 1 + f + 1, T - 1); px = sell[s_, j]; out["깨진 뒤"][n] = {p: [float((any_ & (yr[t] >= a) & (yr[t] < b)).sum() / (v & (yr[t] >= a) & (yr[t] < b)).sum() * 100), float(np.nanmean((px / ent - 1)[any_ & (yr[t] >= a) & (yr[t] < b)]) * 100), float(np.nanmean((end / px - 1)[any_ & (yr[t] >= a) & (yr[t] < b)]) * 100)] for p, (a, b) in YR.items()}
    save("signals", out); print(json.dumps(out, ensure_ascii=False, default=float, indent=None)[:6000])


# 계좌 -----------------------------------------------------------------------------------------------------------------
def curve(a):
    n, seeds, kw = a; E, tr = [], []
    for k in seeds: e, r = F.account(_G["D"], cand(None), *F.PERIODS["전체"], skip=.3, seed=k, warm=F.spread(k), **kw); E.append(e.to_numpy()); tr.append(r.assign(acc=k))
    return n, np.array(E), pd.concat(tr)


def boot(d, n=20000):
    """월별 로그수익률 차이를 석 달씩 묶어 다시 뽑는다. 반환: 연평균 차이, 90% 구간, 0 이하일 확률."""
    v = np.asarray(d); L = len(v); st = np.random.default_rng(0).integers(0, L, (n, L // 3 + 1)); w = v[(st[:, :, None] + np.arange(3)) % L].reshape(n, -1)[:, :L].mean(1) * 1200; return [v.mean() * 1200, *np.quantile(w, [.05, .95]), float((w <= 0).mean())]


def accounts(workers):
    D = F.Data(); R = model(D); out = {}
    with ProcessPoolExecutor(workers, initializer=init, initargs=(R,)) as ex: res = list(ex.map(curve, [(n, range(s, s + 10), kw) for n, kw in (("2차", {}), ("1차", F.V1)) for s in range(0, F.SEEDS, 10)]))
    E = {n: np.vstack([e for m, e, _ in res if m == n]) for n in ("2차", "1차")}; tr = pd.concat([t for m, _, t in res if m == "2차"]); a = D.day(F.PERIODS["전체"][0]); ix = D.dates[a:a + E["2차"].shape[1]]
    c = pd.DataFrame({"2차": E["2차"].mean(0), "1차": E["1차"].mean(0), "lo": np.quantile(E["2차"], .1, 0), "hi": np.quantile(E["2차"], .9, 0)}, ix)
    for m in ("KOSPI", "KOSDAQ"): x = D.index[m].reindex(ix).ffill(); c[m] = x / x.iloc[0]
    c.to_parquet(CACHE / "final2_doc_curve.parquet"); me = np.log(c[["2차", "1차", "KOSPI", "KOSDAQ"]]).resample("ME").last(); lr = me.diff(); lr.iloc[0] = me.iloc[0]
    out["비교"] = {f"{b} {y}": boot((lr["2차"] - lr[b])[str(y):]) for b in ("KOSPI", "KOSDAQ", "1차") for y in (2013, 2019, 2022)}; out["월"] = {str(k.date())[:7]: (np.exp(v) - 1) * 100 for k, v in lr["2차"].items()}
    ye = pd.DataFrame(E["2차"].T, ix).resample("YE").last(); yy = (ye / ye.shift(1).fillna(1.) - 1) * 100; out["연도 범위"] = {k.year: [float(np.quantile(v, .1)), float(v.mean()), float(np.quantile(v, .9))] for k, v in zip(yy.index, yy.to_numpy())}
    q = [stats(pd.Series(e, ix)) for e in E["2차"]]; out["계좌 분포"] = {k: [float(np.quantile([z[k] for z in q], p)) for p in (0, .1, .5, .9, 1)] for k in ("CAGR", "MDD")}; out["최종"] = {k: float(c[k].iloc[-1]) for k in c}; out["지수"] = {m: {p: stats(D.index[m].loc[P[0]:P[1]]) for p, P in F.PERIODS.items()} for m in ("KOSPI", "KOSDAQ")}
    roll = {}
    for h, n in ((245, "1년"), (735, "3년")):
        st = np.arange(0, len(ix) - h, 21); z = (E["2차"][:, st + h] / E["2차"][:, st] - 1) * 100; kp = c.KOSPI.to_numpy(); kz = (kp[st + h] / kp[st] - 1) * 100; roll[n] = dict(손실비율=(z < 0).mean() * 100, 최악=float(z.mean(0).min()), 중앙=float(np.median(z)), 최고=float(z.mean(0).max()), 코스피손실비율=(kz < 0).mean() * 100, 코스피최악=kz.min(), 코스피중앙=float(np.median(kz)), 코스피최고=kz.max())
    out["기간 수익"] = roll
    # 거래의 성격: 계좌 200개의 모든 거래
    x = (tr.px_out / tr.px_in - 1).to_numpy() * 100; o = np.sort(x); out["거래"] = dict(계좌당=len(tr) / F.SEEDS, 승률=(x > 0).mean() * 100, 평균=x.mean(), 중앙=float(np.median(x)), 이익평균=x[x > 0].mean(), 손실평균=x[x <= 0].mean(), 상위5제외=o[:int(len(o) * .95)].mean(), 하위5제외=o[int(len(o) * .05):].mean(), 절반손실=(x <= -50).mean() * 100, 두배=(x >= 100).mean() * 100, 갈림={str(k): float((x <= k).mean() * 100) for k in (-50, -30, -20, -10, 0, 10, 20, 30, 50, 100)})
    b = [-101, -40, -30, -20, -10, 0, 10, 20, 30, 40, 60, 100, 1e9]; out["분포"] = [float(((x > l) & (x <= h)).mean() * 100) for l, h in zip(b, b[1:])]; yb = D.dates.year.to_numpy()[tr.t_in]; out["연도별 거래"] = {int(y): [float((yb == y).sum() / F.SEEDS), float((x[yb == y] > 0).mean() * 100), float(x[yb == y].mean())] for y in np.unique(yb)}
    # 신호를 하나도 놓치지 않은 계좌: 하락 구간, 보유 종목 수, 예시
    S = F.candidates(D); e, r = F.account(D, S, *F.PERIODS["전체"]); v, P = e.to_numpy(), []; w = v.copy(); used = np.zeros(len(v), bool); pk = np.maximum.accumulate(v); dd = v / pk - 1
    while len(P) < 5:
        z = np.where(used, 0, dd); i = int(z.argmin()); s0 = int(np.flatnonzero(v[:i + 1] == pk[i])[-1]); up = np.flatnonzero(v[i:] >= pk[i]); s1 = i + int(up[0]) if len(up) else None; used[s0:(s1 or len(v)) + 1] = True; f = lambda m: float(D.index[m].reindex(ix).iloc[i] / D.index[m].reindex(ix).iloc[s0] * 100 - 100); P.append([str(ix[s0].date()), str(ix[i].date()), str(ix[s1].date()) if s1 else None, float(dd[i] * 100), i - s0, (s1 - i) if s1 else None, f("KOSDAQ"), f("KOSPI")])
    out["하락"] = P; n = np.zeros(D.T + 2, int); np.add.at(n, r.t_in, 1); np.add.at(n, r.t_out + (~r.closed.astype(bool)), -1); h = n.cumsum()[a + 60:a + len(v)]; out["보유"] = dict(평균=h.mean(), 꽉참=(h == SLOTS).mean() * 100, 열다섯이하=(h <= 15).mean() * 100, 최소=int(h.min()), 주당매수=len(r) / (len(v) / 5), 매수없는날=100 - len(np.unique(r.t_in)) / len(v) * 100)
    cs = np.bincount(S[0], minlength=D.T)[a:a + len(v)]; out["후보"] = dict(평균=cs.mean(), 없는날=(cs == 0).mean() * 100, 중앙=float(np.median(cs)), 최대=int(cs.max()), 산비율=len(r) / cs.sum() * 100)
    r["ret"] = (r.px_out / r.px_in - 1) * 100; dt = lambda t: str(D.dates[t].date()); row = lambda z: [str(D.names[z.j]), str(D.tickers[z.j]), dt(z.t_in), dt(z.t_out), float(z.ret)]; q = r.sort_values("ret"); out["최악"] = [row(z) for z in q.head(8).itertuples()]; out["최고"] = [row(z) for z in q.tail(8)[::-1].itertuples()]
    val = D.val20[r.t_sig, r.j]; rec = D.dates.year.to_numpy()[r.t_in] >= 2022; out["거래대금"] = dict(중앙=float(np.median(val[rec]) / 1e8), 하위10=float(np.quantile(val[rec], .1) / 1e8), 초과={str(m): [float((m * 1e4 / SLOTS > val[rec] * p).mean() * 100) for p in (.001, .005, .01)] for m in (1000, 3000, 5000, 10000, 30000)})
    # 하루 예시: 2025년 이후 산 종목, 갭으로 뺀 종목, 자리가 없어 못 산 종목이 모두 있는 가장 최근 날
    C, O = D.aclose, D.aopen; ex_ = None
    for t in range(D.T - 3, D.day("2025-01-02"), -1):
        k = np.flatnonzero(S[0] == t); held = r[(r.t_in <= t) & (r.t_out > t)]; free = SLOTS - len(held) + int((held.t_out == t + 1).sum()); k = k[~np.isin(S[1][k], held.j)]; k = k[np.argsort(-S[2][k], kind="stable")]; g = O[t + 1, S[1][k]] / C[t, S[1][k]] - 1; pick = np.arange(len(k)) < free
        if 4 <= len(k) <= 9 and (pick & (g > F.GAP)).any() and (pick & (g <= F.GAP)).any() and (~pick).any():
            bought = set(r[r.t_sig == t].j); assert bought == set(S[1][k][pick & (g <= F.GAP)]), (t, bought); ex_ = dict(날=dt(t), 다음날=dt(t + 1), 보유=len(held), 아침매도=int((held.t_out == t + 1).sum()), 빈자리=free, 표=[[str(D.names[y]), str(D.tickers[y]), float(D.rawclose[t, y]), float((C[t, y] / D.ma250[t, y] - 1) * 100), float(D.val20[t, y] / D.mcap[t, y] * 100), float(S[2][z]), float(D.rawopen[t + 1, y]), float(g_ * 100), float(D.rawclose[t + 1, y]), "자리 없음" if not p_ else "갭 제외" if g_ > F.GAP else "매수"] for z, y, g_, p_ in zip(k, S[1][k], g, pick)]); break
    out["하루"] = ex_; done = r[r.closed.astype(bool) & (r.t_in >= D.day("2026-01-02"))]; out["예시"] = []
    for lab, z, m in (("이익", done[done.ret > 0], out["거래"]["이익평균"]), ("손실", done[done.ret <= 0], out["거래"]["손실평균"])):
        y = z.iloc[int((z.ret - m).abs().argmin())]; j, t0, t1 = int(y.j), int(y.t_sig) - 120, min(int(y.t_out) + 15, D.T - 1); sl = slice(t0, t1 + 1); rd = lambda M: [round(float(u), 1) for u in M[sl, j]]; f = D.rawclose[y.t_sig, j] / C[y.t_sig, j]
        out["예시"].append(dict(구분=lab, 이름=str(D.names[j]), 코드=str(D.tickers[j]), 수익=float(y.ret), 순위=float(y["rank"]), 신호=int(y.t_sig) - t0, 매수=int(y.t_in) - t0, 매도=int(y.t_out) - t0, t=[dt(u) for u in range(t0, t1 + 1)], c=rd(C * f), m=rd(D.ma250 * f), u=rd((D.ma250 + K * D.sd250) * f), 신호종가=float(D.rawclose[y.t_sig, j]), 시가=float(D.rawopen[y.t_in, j]), 매수가=float(D.rawclose[y.t_in, j]), 매도가=float(D.rawopen[y.t_out, j]), 이격=float((C[y.t_sig, j] / D.ma250[y.t_sig, j] - 1) * 100), 회전율=float(D.val20[y.t_sig, j] / D.mcap[y.t_sig, j] * 100)))
    pkd = c["2차"].idxmax(); f = lambda x: float(x.iloc[-1] / x[pkd] * 100 - 100); out["지금"] = dict(고점=str(pkd.date()), 바닥=str((c["2차"] / c["2차"].cummax())[pkd:].idxmin().date()), 바닥하락=float((c["2차"][pkd:].min() / c["2차"][pkd] - 1) * 100), 하락=f(c["2차"]), 한계좌=float((v[-1] / v.max() - 1) * 100), KOSPI=f(c.KOSPI), KOSDAQ=f(c.KOSDAQ))
    sj = np.unique(S[1][S[0] >= a]); gone = ~np.isfinite(D.rawclose[-1]); out["상폐"] = dict(신호종목=len(sj), 상폐신호=int(gone[sj].sum()), 거래종목=int(r.j.nunique()), 상폐거래종목=int(gone[r.j.unique()].sum())); out["채우기"] = int(np.flatnonzero(n.cumsum()[a:] >= SLOTS)[0]) + 1
    n1 = r[r.closed.astype(bool)]; out["보유일"] = dict(정확히40=float(((n1.t_out - n1.t_in) == HOLD).mean() * 100), 더길게=int(((n1.t_out - n1.t_in) > HOLD).sum()), 최장=int((n1.t_out - n1.t_in).max()))
    k = S[0] == D.T - 1; out["마지막날"] = [[str(D.names[y]), str(D.tickers[y]), float(z), float(D.rawclose[-1, y])] for y, z in sorted(zip(S[1][k], S[2][k]), key=lambda q: -q[1])]; save("accounts", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("월", "예시")}, ensure_ascii=False, default=lambda v: round(float(v), 3))[:9000]); print([{k: v for k, v in z.items() if k not in "tcmu"} for z in out["예시"]])


if __name__ == "__main__":
    what = sys.argv[1]; signals() if what == "signals" else {"rules": rules, "shake": shake, "accounts": accounts}[what](int(sys.argv[2]))
