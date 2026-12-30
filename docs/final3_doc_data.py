"""3차 버전 설명서에 들어갈 성과와 거래 숫자를 계산한다. 인자: rules 작업수 | lucky 작업수 | signals | curves 작업수 | accounts. accounts는 curves가 끝난 뒤에, 나머지는 동시에 돌려도 된다.
rules: 규칙을 하나씩 바꿨을 때의 계좌 성과 -> results_final3_rules.csv, lucky: 크게 번 종목을 뺐을 때 -> results_final3_lucky.csv, signals: 신호 단위의 초과수익, curves와 accounts: 계좌 추이와 거래의 성격 -> cache/final3_doc_*
점수 차이, 종목 수처럼 final_strategy3.py가 이미 잰 것은 results_final3.csv에서 읽는다."""
import _root
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.special import ndtr

import final2_doc_data as M
import final_strategy3 as F
from build_cache import CACHE, RESULTS
from engine import COMMISSION, TAX, stats
from final2_doc_data import P3, YR, band, boot, model, picks, stop, take, trail
from final_strategy import K, MAX_GAP, MAX_TURNOVER, MIN_PRICE, MIN_VALUE, SLIP

warnings.filterwarnings("ignore")
FAKES, _G = 8, {}
def tmp(n): return CACHE / f"final3_doc_tmp_{sys.argv[1]}_{n}.npy"     # 여러 계산을 동시에 돌려도 겹치지 않는 임시 파일. 끝나면 지운다


def ready(D, days=()):
    np.save(tmp("rank"), model(D)); np.save(tmp("H"), F.scores(D)); [np.save(tmp(f"h{d}"), F.scores(D, d)) for d in days]


def clean(): [f.unlink() for f in CACHE.glob(f"final3_doc_tmp_{sys.argv[1]}_*.npy")]


def save(name, o): json.dump(o, open(CACHE / f"final3_doc_{name}.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)


# 계좌 단위: 규칙을 하나씩 바꾼다 -----------------------------------------------------------------------------------------
def days(x, D, t, j, p): return t - p["t"] >= x - 1                  # 다음 날 종가에 팔면 산 날부터 x거래일 뒤다
def low(x, D, t, j, p): return _G["H"][t, j] < x
def below(m, D, t, j, p): return D.aclose[t, j] < D.ma(m)[t, j]
def either(a, b, D, t, j, p): return take(a, D, t, j, p) or stop(b, D, t, j, p)


def variants():
    inf = 9e9; L = lambda f, *x: dict(leave=partial(f, *x)); only = lambda f, *x: dict(swap=None, dry=None, **L(f, *x))
    V = [("기준", "3차 버전", {})] + [("상단선", f"{k:g}σ", dict(S=("k", k))) for k in (1., 1.3, 1.5, 1.8, 2., 2.3)]
    V += [("이격", n, dict(S=("gap", x))) for n, x in (("20%", .2), ("35%", .35), ("조건 없음", inf))] + [("회전율", n, dict(S=("turn", x))) for n, x in (("3%", .03), ("6%", .06), ("조건 없음", inf))] + [("두 조건", "둘 다 없음", dict(S=("both", inf)))]
    V += [("시가 갭", n, dict(gap=x)) for n, x in (("1%", .01), ("2%", .02), ("5%", .05))] + [("점수 차이", n, dict(swap=x)) for n, x in (("40점", .4), ("50점", .5), ("바꾸지 않음", None))] + [("매도 방법", "팔지 않음(끝까지 보유)", dict(swap=None, dry=None)), ("매도 방법", "교체만 함(점수가 없어도 팔지 않음)", dict(dry=None))] + [("점수", "무작위 점수로 교체", dict(fake=True)), ("점수", "무작위 점수, 교체 횟수를 비슷하게", dict(fake=True, swap=.45))]
    V += [("놓친 신호", n, dict(skip=x)) for n, x in (("0%", 0.), ("50%", .5), ("70%", .7))] + [("슬리피지", f"{x:.1%}", dict(slip=x)) for x in (0., .001, .003, .01)]
    V += [("매도 방법", f"{x}거래일 뒤", only(days, x)) for x in (20, 40, 80)] + [("매도 방법", "보유 중 고점보다 20% 하락", only(trail, .2)), ("매도 방법", "매수가보다 30% 오르거나 15% 내림", only(either, .3, .15)), ("매도 방법", "120일선 아래로 내려감", only(below, 120)), ("매도 방법", "점수가 40점 아래로 내려감", only(low, .4))]
    V += [("더한 규칙", n, L(*a)) for n, a in (("손절 −15%", (stop, .15)), ("손절 −20%", (stop, .2)), ("손절 −30%", (stop, .3)), ("익절 +50%", (take, .5)), ("익절 +100%", (take, 1.)), ("고점 대비 −20%", (trail, .2)), ("고점 대비 −30%", (trail, .3)), ("250일선 아래로 내려가면 매도", (band, 0.)), ("최대 60거래일 보유", (days, 60)), ("최대 120거래일 보유", (days, 120)))]
    return V


def init(kind=None):
    D = _G["D"] = F.Data(); M._G["R"] = np.load(tmp("rank"), mmap_mode="r"); _G["H"] = np.load(tmp("H"), mmap_mode="r"); _G["S"] = {}


def near(k, gap, turn):
    """picks와 같은 신호를 빨리 고른다. 흔드는 범위의 가장 넓은 조건에 걸리는 칸만 한 번 추려 두고 거기서만 계산한다."""
    if "near" not in _G:
        D = _G["D"]; C, A, B = D.aclose, D.ma250, D.sd250
        with np.errstate(all="ignore"): w = D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE) & D.kosdaq & (C > A + 1.49 * B) & (C / A - 1 < .31) & (D.val20 / D.mcap < .049); w[0] = False; w[1:] &= C[:-1] <= A[:-1] + 1.81 * B[:-1]
        t, j = np.nonzero(w); R = M._G["R"]; _G["near"] = t, j, C[t, j], A[t, j], B[t, j], C[t - 1, j], A[t - 1, j], B[t - 1, j], D.val20[t, j] / D.mcap[t, j], np.where(np.isfinite(R).any(1)[t], np.nan_to_num(R[t, j], nan=.5), np.nan)
    t, j, c, a, b, c0, a0, b0, v, r = _G["near"]; w = (c > a + k * b) & (c0 <= a0 + k * b0) & (c / a - 1 < gap) & (v < turn); return t[w], j[w], r[w]


def cand(key):
    if key not in _G["S"]: n, x = key or ("k", K); _G["S"][key] = picks(_G["D"], **({"gap": x, "turn": x} if n == "both" else {n: x}))
    return _G["S"][key]


def job(a):
    kind, name, per, seeds, kw = a; kw = dict(skip=.3) | kw; S = cand(kw.pop("S", None)); fake = kw.pop("fake", False); o = []
    for k in seeds:
        H = _G["H"]
        if fake: Z = np.load(tmp(f"fake{k % FAKES}"), mmap_mode="r"); S, H = (*cand(None)[:2], Z[cand(None)[0], cand(None)[1]]), np.load(tmp(f"fakeH{k % FAKES}"), mmap_mode="r")
        e, r, top = F.account(_G["D"], S, H, *F.PERIODS[per], seed=k, warm=F.spread(k), **kw); q = stats(e); x = r.px_out / r.px_in - 1
        o.append((kind, name, per, q["CAGR"], q["MDD"], q["Sharpe"], len(r) / (len(e) / 5), (r.t_out - r.t_in).mean(), (x > 0).mean() * 100, x.mean() * 100, np.quantile(top, .95) * 100))
    return o


def fake(c):
    """모델 점수와 같은 빠르기로 변하지만 아무 뜻이 없는 점수. 모델 점수가 없는 칸은 똑같이 중간(0.5)으로 둔다."""
    R = np.load(tmp("rank"), mmap_mode="r"); on = np.isfinite(R).any(1); rho = _G["rho"]; g = np.random.default_rng(c); z = g.standard_normal(R.shape[1]); Z = np.full(R.shape, np.nan, np.float32)
    for t in np.flatnonzero(on): z = rho * z + np.sqrt(1 - rho ** 2) * g.standard_normal(len(z)); Z[t] = np.where(np.isfinite(R[t]), ndtr(z), .5)
    np.save(tmp(f"fake{c}"), Z); np.save(tmp(f"fakeH{c}"), pd.DataFrame(Z).rolling(F.SMOOTH, min_periods=1).mean().to_numpy(np.float32))


def init_rho(rho): _G["rho"] = rho


def rules(workers):
    D = F.Data(); ready(D); R = np.load(tmp("rank")); D.ma(120)
    a, b = R[1:].ravel()[::7], R[:-1].ravel()[::7]; w = np.isfinite(a) & np.isfinite(b); rho = float(np.corrcoef(a[w], b[w])[0, 1]); print("점수의 하루 자기상관", round(rho, 3))
    with ProcessPoolExecutor(FAKES // 2, initializer=init_rho, initargs=(rho,)) as ex: list(ex.map(fake, range(FAKES)))
    J = sorted(((k, n, p, range(s, s + 20), kw) for k, n, kw in variants() for p in P3 for s in range(0, F.SEEDS, 20)), key=lambda a: str(a[4].get("S", "")))
    with ProcessPoolExecutor(workers, initializer=init) as ex: d = pd.DataFrame([x for o in ex.map(job, J) for x in o], columns=["종류", "규칙", "기간", "연수익", "최대하락", "샤프", "주당매수", "보유일", "승률", "거래평균", "최대비중"])
    order = [(k, n) for k, n, _ in variants()]; g = d.groupby(["종류", "규칙", "기간"]); t = g.mean().assign(하위10=g.연수익.quantile(.1), 상위10=g.연수익.quantile(.9)).reindex([(*k, p) for k in order for p in P3]); t.round(3).to_csv(RESULTS / "results_final3_rules.csv", encoding="utf-8-sig")
    print(t[["연수익", "최대하락", "주당매수", "보유일"]].unstack("기간").reindex(pd.MultiIndex.from_tuples(order)).round(1).to_string()); old = pd.read_csv(RESULTS / "results_final3.csv", encoding="utf-8-sig").set_index(["설정", "기간"])
    print("results_final3.csv의 3차와의 차이", float(max(abs(t.loc[("기준", "3차 버전", p), c] - old.loc[("3차", p), c]) for p in P3 for c in ("연수익", "최대하락"))))
    clean()


# 크게 번 종목을 뺐을 때 --------------------------------------------------------------------------------------------------
KIND = {"3차": {}, "2차": {}, "2차, 10종목": dict(slots=10)}
def lucky_job(a):
    name, per, k, seeds, cut = a; D = _G["D"]; S = cand(None); S = tuple(x[~np.isin(np.arange(len(S[0])), cut)] for x in S) if len(cut) else S; o = []
    for s in seeds:
        c = dict(skip=.3, seed=s, warm=F.spread(s)); e, r = (F.account(D, S, _G["H"], *F.PERIODS[per], **c) if name == "3차" else F.V2.account(D, S, *F.PERIODS[per], **KIND[name], **c))[:2]; q = stats(e); o.append((name, per, k, s, q["CAGR"], q["MDD"], r[["t_sig", "j"]].assign(ret=r.px_out / r.px_in - 1)))
    return o


def lucky(workers):
    """계좌 200개의 이익에 가장 많이 보탠 종목 1·3·5개를 빼고 다시 돌린다. 뺀 종목은 그 신호의 앞뒤 60거래일 신호까지 모두 뺀다."""
    D = F.Data(); ready(D); M._G["R"] = np.load(tmp("rank")); S = picks(D); out = []; who = {}
    with ProcessPoolExecutor(workers, initializer=init) as ex:
        base = [x for o in ex.map(lucky_job, [(n, p, 0, range(s, s + 20), []) for n in KIND for p in P3 for s in range(0, F.SEEDS, 20)]) for x in o]; J = []; out += [x[:6] for x in base]
        for n in KIND:
            for p in P3:
                g = pd.concat([x[6] for x in base if x[0] == n and x[1] == p]).groupby(["t_sig", "j"]).ret.agg(["sum", "mean", "size"]).sort_values("sum", ascending=False); top = []
                for (t, j), v in zip(g.index, g.to_numpy()):
                    if all(j != b or abs(t - a) > 60 for a, b, _ in top): top.append((t, j, v))
                    if len(top) == 5: break
                who[f"{n} {p}"] = [[str(D.names[j]), str(D.dates[t].date()), float(v[1] * 100), float(v[2] / F.SEEDS * 100)] for t, j, v in top]
                for k in (1, 3, 5): cut = np.flatnonzero(np.any([(S[1] == j) & (abs(S[0] - t) <= 60) for t, j, _ in top[:k]], axis=0)); J += [(n, p, k, range(s, s + 20), cut) for s in range(0, F.SEEDS, 20)]
        out += [x[:6] for o in ex.map(lucky_job, J) for x in o]
    d = pd.DataFrame(out, columns=["설정", "기간", "뺀 종목 수", "계좌", "연수익", "최대하락"]); t = d.groupby(["설정", "기간", "뺀 종목 수"], sort=False)[["연수익", "최대하락"]].mean(); t.round(3).to_csv(RESULTS / "results_final3_lucky.csv", encoding="utf-8-sig"); print(t.unstack("뺀 종목 수").round(1).to_string()); save("lucky", who); clean(); print(json.dumps(who, ensure_ascii=False))


# 신호 단위 ------------------------------------------------------------------------------------------------------------
def signals():
    """다음 날 종가(또는 시가)에 사서 40거래일 뒤 종가에 판 수익률에서, 같은 기간 코스닥 대상 종목(1,000원 이상) 평균을 뺀다. 비용은 빼지 않는다."""
    D = F.Data(); R = M._G["R"] = model(D); H = F.scores(D); C, O, T = D.aclose, D.aopen, D.T; kq = D.kosdaq; U = D.universe(min_value=MIN_VALUE, min_price=F.FLOOR) & kq; out = {}
    Cf = pd.DataFrame(C).ffill().to_numpy(); yr = D.dates.year.to_numpy(); per = lambda t, p: (yr[t] >= YR[p][0]) & (yr[t] < YR[p][1])
    def pick(**q): t, j, r = picks(D, **q); w = D.rawclose[t, j] >= F.FLOOR; return t[w], j[w], r[w]
    def ahead(t, j, h, P):                                               # t+1일에 P로 사서 h거래일 뒤 종가까지, 시장 평균보다
        x = np.full(len(t), np.nan)
        for d in np.unique(t[t + 1 + h < T]): u = np.flatnonzero(U[d]); i = t == d; x[i] = Cf[d + 1 + h, j[i]] / P[d + 1, j[i]] - np.nanmean(Cf[d + 1 + h, u] / P[d + 1, u])
        return x
    def excess(t, j, buy="C", h=40): x = ahead(t, j, h, C if buy == "C" else O); x[~np.isfinite(O[np.minimum(t + 1, T - 1), j])] = np.nan; return x
    def by(x, t, w=None): w = np.isfinite(x) if w is None else w & np.isfinite(x); return {p: [int((w & per(t, p)).sum()), float(np.mean(x[w & per(t, p)]) * 100)] for p in YR}
    a0 = D.day("2013-01-01"); L = np.isfinite(D.rawclose) & kq; day = lambda m: float(m[a0:].sum(1).mean()); b2 = D.signals(k=K, min_value=MIN_VALUE, min_price=F.FLOOR) & kq
    with np.errstate(all="ignore"): g27, tn = C / D.ma250 - 1 < MAX_GAP, D.val20 / D.mcap < MAX_TURNOVER; hi = C > D.ma250 + K * D.sd250
    out["깔때기"] = [["코스닥 상장 종목", day(L)], ["보통주, 스팩 제외, 최근 20일 거래정지 없음, 상장 250일 이상", day(D.eligible & kq)], ["20일 평균 거래대금 3억원 이상, 주가 1,000원 이상", day(U)], ["종가가 상단선 위", day(U & hi)], ["그중 어제는 상단선 아래였던 종목(돌파)", day(b2)], ["250일선보다 27% 넘게 높지 않음", day(b2 & g27)], ["20일 평균 회전율 4.3% 미만", day(b2 & g27 & tn)]]; out["상단선 위 비율"] = float((U & hi)[a0:].sum() / U[a0:].sum() * 100)
    t, j = np.nonzero(b2); x = excess(t, j); g, q = g27[t, j], tn[t, j]; out["조건별"] = {n: by(x, t, w) for n, w in (("돌파 전체", g | True), ("두 조건 통과", g & q), ("이격 27% 이상이라 뺀 종목", ~g), ("회전율 4.3% 이상이라 뺀 종목", ~q))}
    s = R[t, j]; w = yr[t] >= 2013; out["까닭"] = dict(통과=float(np.nanmean(s[w & g & q]) * 100), 이격=float(np.nanmean(s[w & ~g]) * 100), 회전율=float(np.nanmean(s[w & ~q]) * 100))   # 두 조건에 걸린 종목의 점수
    out["상단선별"] = {}
    for k in (1., 1.3, 1.5, 1.65, 1.8, 2., 2.3): t, j, _ = pick(k=k); out["상단선별"][f"{k:g}σ"] = by(excess(t, j), t)
    a_, b_, _ = picks(D); out["1000원 미만 신호"] = float((D.rawclose[a_, b_] < F.FLOOR)[yr[a_] >= 2013].mean() * 100)
    t, j, r = pick(); x = excess(t, j); y = excess(t, j, "O"); B5 = ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.)); lab = lambda lo, hi_: f"{lo * 100:.0f}~{hi_ * 100:.0f}점"; out["순위"] = {lab(*b): by(x, t, (r > b[0]) & (r <= b[1])) for b in B5}; w = yr[t] >= 2013; out["신호 점수"] = [float(np.quantile(r[w], q)) for q in (.1, .25, .5, .75, .9)]
    m = np.minimum(t + 1, T - 1); gap = O[m, j] / C[t, j] - 1; e = [-1, -.03, -.01, 0, .01, .02, .03, .05, .31]; ln = ["−3% 이하", "−3 ~ −1%", "−1 ~ 0%", "0 ~ 1%", "1 ~ 2%", "2 ~ 3%", "3 ~ 5%", "5% 초과"]
    out["갭"] = {n: dict(종가=by(x, t, (gap > a) & (gap <= b)), 시가=by(y, t, (gap > a) & (gap <= b))) for n, a, b in zip(ln, e, e[1:])}; w = gap > F.GAP; out["갭 비율"] = {p: float(np.mean(w[per(t, p)]) * 100) for p in YR}
    v = pd.DataFrame(C).pct_change(fill_method=None).rolling(20).std().to_numpy()[t, j] * 100; z = yr[t] >= 2013; f = lambda h: dict(뜬비율=float((gap[h] > F.GAP).mean() * 100), 변동성=float(np.nanmedian(v[h])), 거래대금=float(np.median(D.val20[t, j][h]) / 1e8)); out["까닭"] |= {"높은 점수": f(z & (r > .8)), "낮은 점수": f(z & (r <= .2))}
    # 산 뒤 h거래일째: 그때까지의 초과수익, 점수의 평균, 점수가 없는 비율
    keep = ~w & np.isfinite(O[m, j]) & (t >= a0); t, j = t[keep], j[keep]; hs = list(range(0, 121, 5)); cur = {p: [] for p in ("2013-18", "2019-26")}; sc, no = {p: [] for p in cur}, []
    for h in hs:
        z = ahead(t, j, h, C); full = t + 122 < T; d = np.minimum(t + 1 + h, T - 1); alive = full & np.isfinite(C[d, j])
        for p in cur: v = full & per(t, p); cur[p].append(float(np.nanmean(z[v]) * 100)); v = alive & per(t, p) & np.isfinite(R[d, j]); sc[p].append(float(R[d, j][v].mean() * 100))
        no.append(float(np.mean(~np.isfinite(R[d, j][alive])) * 100))
    out["보유일"] = dict(h=hs, 점수=sc, 점수없음=no, **cur)
    # 보유 중의 점수가 그 뒤 20거래일을 가르는지: 산 뒤 5~120거래일째를 5일 간격으로 모두 모은다
    A = []
    for h in range(5, 121, 5):
        w = t + 1 + h + 21 < T; d, k = (t + 1 + h)[w], j[w]; w = np.isfinite(O[d, k]) & np.isfinite(C[d, k]); d, k = d[w], k[w]; A.append(np.c_[d, k, ahead(d, k, 20, C), H[d, k], np.isfinite(R[d, k])])
    A = np.vstack(A); d, z, s, ok = A[:, 0].astype(int), A[:, 2], A[:, 3], A[:, 4] > 0; out["보유 점수"] = {**{lab(*b): by(z, d, ok & (s > b[0]) & (s <= b[1])) for b in B5}, "점수 없음": by(z, d, ~ok), "전체": by(z, d)}
    save("signals", out); print(json.dumps(out, ensure_ascii=False, default=lambda v: round(float(v), 3))[:7000])


# 계좌 -----------------------------------------------------------------------------------------------------------------
def curve(a):
    """계좌 묶음. 흔듦은 규칙의 숫자까지 조금씩 바꾼 계좌(final_strategy3.shake_job과 같은 숫자)."""
    n, seeds = a; E, tr, tp = [], [], []; P = F.PERIODS["전체"]; D = _G["D"]
    for k in seeds:
        if n.startswith("흔듦"):
            g = np.random.default_rng(10 ** 5 + k); S = near(k=g.uniform(1.5, 1.8), gap=g.uniform(.24, .30), turn=g.uniform(.038, .048)); h = int(g.integers(35, 46)); c = dict(gap=g.uniform(.02, .05), skip=.3, seed=k, warm=F.spread(k, h)); sw, d, dr, lo = g.uniform(.1, .3), int(g.choice([3, 5, 10])), int(g.integers(3, 8)), g.uniform(.3, .5)
            E.append((F.V2.account(D, S, *P, hold=h, **c)[0] if n == "흔듦 2차" else F.account(D, S, np.load(tmp(f"h{d}"), mmap_mode="r"), *P, swap=sw, dry=dr, low=lo, **c)[0]).to_numpy()); continue
        c = dict(skip=.3, seed=k, warm=F.spread(k))
        if n == "2차": E.append(F.V2.account(D, cand(None), *P, **c)[0].to_numpy()); continue
        e, r, top = F.account(D, cand(None), _G["H"], *P, **c); E.append(e.to_numpy()); tr.append(r.assign(acc=k)); tp.append(top.astype(np.float32))
    return n, np.array(E), pd.concat(tr) if tr else None, np.array(tp)


def evening(D, S, H, r, t):
    """거래 목록만 보고 t일 저녁을 다시 만든다. 반환: 보유 종목, 점수순으로 세운 신호 종목, 다음 날 할 일 [(신호 번호, 팔 종목 또는 -1)], 점수가 내내 없어 팔 종목."""
    held = r.j[(r.t_in <= t) & ((r.t_out > t) | ~r.closed.astype(bool))].to_numpy(); a, b = np.searchsorted(S[0], [t, t + 1]); k = np.arange(a, b); k = k[(D.rawclose[t, S[1][k]] >= F.FLOOR) & (S[2][k] >= F.LOW) & ~np.isin(S[1][k], held)]; k = k[np.argsort(-S[2][k], kind="stable")]
    out = [j for j in held if F.absent(D)[t, j] >= F.DRY and np.isfinite(D.aopen[t, j])]; free = F.SLOTS - len(held) + len(out); plan = [(i, -1) for i in k[:free]]; weak = sorted((H[t, j], j) for j in held if np.isfinite(D.aopen[t, j]) and j not in out)
    for i, (h, j) in zip(k[free:], weak):
        if not S[2][i] > h + F.SWAP: break
        plan.append((i, j))
    return held, k, plan, out


def verdict(D, t, j, out):
    """t일에 새 종목 j를 사고 out을 팔 수 있었는지."""
    bad = lambda i: not np.isfinite(D.aopen[t, i])
    if bad(j): return "새 종목 거래정지"
    if D.aopen[t, j] > D.aclose[t - 1, j] * (1 + F.GAP): return "갭 제외"
    if D.rawclose[t, j] >= D.base[t, j] * (1 + D.lim[t] - .005): return "상한가"
    if out >= 0 and (bad(out) or D.pend[t, out] or D.rawclose[t, out] <= D.base[t, out] * (1 - D.lim[t] + .005)): return "팔 종목을 팔 수 없음"
    return "교체" if out >= 0 else "매수"


NAMES = ("흔듦 3차", "흔듦 2차", "3차", "2차")
def curves(workers):
    ready(F.Data(), (3, 5, 10))
    with ProcessPoolExecutor(workers, initializer=init) as ex: res = list(ex.map(curve, [(n, range(s, s + 10)) for n in NAMES for s in range(0, F.SEEDS, 10)]))
    np.savez(CACHE / "final3_doc_curves.npz", tops=np.vstack([x[3] for x in res if x[0] == "3차"]), **{n: np.vstack([x[1] for x in res if x[0] == n]) for n in NAMES}); pd.concat([x[2] for x in res if x[0] == "3차"]).reset_index(drop=True).to_parquet(CACHE / "final3_doc_trades.parquet"); clean()


def without_top(D, per):
    """코스피를 시가총액 비중으로 다시 만들고, 가장 많이 번 종목을 뺀 연 수익률을 구한다."""
    a, b = D.day(F.PERIODS[per][0]), D.day(F.PERIODS[per][1], "right") - 1; k = D.kosdaq if D.kosdaq.ndim == 2 else np.broadcast_to(D.kosdaq, D.aclose.shape); C = pd.DataFrame(D.aclose[a - 1:b + 1]).ffill().to_numpy()
    with np.errstate(all="ignore"): r = np.nan_to_num(C[1:] / C[:-1] - 1); w = np.nan_to_num(pd.DataFrame(np.where(k[a - 1:b + 1], np.nan, D.mcap[a - 1:b + 1])).ffill(limit=20).to_numpy()[:-1])
    f = lambda w: float((np.prod(1 + (w * r).sum(1) / w.sum(1)) ** (245 / len(r)) - 1) * 100); j = int((w / w.sum(1)[:, None] * r).sum(0).argmax()); v = w.copy(); v[:, j] = 0; return dict(이름=str(D.names[j]), 전체=f(w), 뺌=f(v))


def accounts():
    D = F.Data(); R = model(D); H = F.scores(D); out = {}; z = np.load(CACHE / "final3_doc_curves.npz"); E = {n: z[n] for n in NAMES}; tops = z["tops"]; tr = pd.read_parquet(CACHE / "final3_doc_trades.parquet"); a = D.day(F.PERIODS["전체"][0]); ix = D.dates[a:a + E["3차"].shape[1]]
    c = pd.DataFrame({"3차": E["3차"].mean(0), "2차": E["2차"].mean(0), "lo": np.quantile(E["3차"], .1, 0), "hi": np.quantile(E["3차"], .9, 0)}, ix)
    for m in ("KOSPI", "KOSDAQ"): x = D.index[m].reindex(ix).ffill(); c[m] = x / x.iloc[0]
    c.to_parquet(CACHE / "final3_doc_curve.parquet"); me = c["3차"].resample("ME").last(); out["월"] = {str(k.date())[:7]: v * 100 for k, v in (me / me.shift(1).fillna(1.) - 1).items()}
    # 우연일 확률: 숫자를 흔든 계좌들의 월 수익률 평균에서 비교 대상을 뺀다
    mon = lambda e: (lambda v: (v / v.shift(1).fillna(1.) - 1).mean(axis=1))(pd.DataFrame(e.T, ix).resample("ME").last()); q = {"3차": mon(E["흔듦 3차"]), "2차": mon(E["흔듦 2차"]), **{m: mon(c[[m]].to_numpy().T) for m in ("KOSPI", "KOSDAQ")}}; out["비교"] = {f"{b} {y}": boot((q["3차"] - q[b])[str(y):]) for b in ("KOSPI", "KOSDAQ", "2차") for y in (2013, 2019, 2022)}
    ye = pd.DataFrame(E["3차"].T, ix).resample("YE").last(); yy = (ye / ye.shift(1).fillna(1.) - 1) * 100; out["연도 범위"] = {k.year: [float(np.quantile(v, .1)), float(v.mean()), float(np.quantile(v, .9))] for k, v in zip(yy.index, yy.to_numpy())}
    z = [stats(pd.Series(e, ix)) for e in E["3차"]]; out["계좌 분포"] = {k: [float(np.quantile([v[k] for v in z], p)) for p in (0, .1, .5, .9, 1)] for k in ("CAGR", "MDD")}; out["최종"] = {k: float(c[k].iloc[-1]) for k in c}; out["지수"] = {m: {p: stats(D.index[m].loc[P[0]:P[1]]) for p, P in F.PERIODS.items()} for m in ("KOSPI", "KOSDAQ")}
    roll = {}
    for h, n in ((245, "1년"), (735, "3년")):
        st = np.arange(0, len(ix) - h, 21); z = (E["3차"][:, st + h] / E["3차"][:, st] - 1) * 100; kp = c.KOSPI.to_numpy(); kz = (kp[st + h] / kp[st] - 1) * 100; w = int(z.mean(0).argmin()); roll[n] = dict(손실비율=(z < 0).mean() * 100, 최악=float(z.mean(0).min()), 최악시작=str(ix[st[w]].date()), 중앙=float(np.median(z)), 최고=float(z.mean(0).max()), 코스피손실비율=(kz < 0).mean() * 100, 코스피최악=kz.min(), 코스피중앙=float(np.median(kz)), 코스피최고=kz.max())
    out["기간 수익"] = roll; w = E["3차"] / np.maximum.accumulate(E["3차"], 1) - 1; out["비중"] = dict(보통=float(np.median(tops) * 100), 상위5=float(np.quantile(tops, .95) * 100), 스무이상=float((tops >= .2).mean() * 100), 계좌최대=[float(np.quantile(tops.max(1), p) * 100) for p in (0, .5, .9, 1)])
    # 거래의 성격: 계좌 200개의 모든 거래
    x = (tr.px_out / tr.px_in - 1).to_numpy() * 100; o = np.sort(x); hd = (tr.t_out - tr.t_in).to_numpy(); done = tr.closed.to_numpy(bool); y0 = D.dates.year.to_numpy()
    out["거래"] = dict(계좌당=len(tr) / F.SEEDS, 승률=(x > 0).mean() * 100, 평균=x.mean(), 중앙=float(np.median(x)), 이익평균=x[x > 0].mean(), 손실평균=x[x <= 0].mean(), 상위5제외=o[:int(len(o) * .95)].mean(), 하위5제외=o[int(len(o) * .05):].mean(), 절반손실=(x <= -50).mean() * 100, 두배=(x >= 100).mean() * 100, 갈림={str(k): float((x <= k).mean() * 100) for k in (-50, -30, -20, -10, 0, 10, 20, 30, 50, 100)}, 보유평균=hd[done].mean(), 보유중앙=float(np.median(hd[done])), 보유상위10=float(np.quantile(hd[done], .9)), 보유최장=int(hd[done].max()), 상장폐지=float((done & (tr.new == -1)).sum() / F.SEEDS), 팔기만=float((done & (tr.new == -2)).sum() / F.SEEDS), 점수없음=float((done & (tr.new == -3)).sum() / F.SEEDS), 점수없음평균=float(x[done & (tr.new == -3)].mean()), 살때점수=float(tr["rank"].mean() * 100), 팔때점수=float(tr.score[done & (tr.new >= 0)].mean() * 100))
    b = [-101, -40, -30, -20, -10, 0, 10, 20, 30, 40, 60, 100, 1e9]; out["분포"] = [float(((x > l) & (x <= h)).mean() * 100) for l, h in zip(b, b[1:])]; yb = y0[tr.t_in]; out["연도별 거래"] = {int(y): [float((yb == y).sum() / F.SEEDS), float((x[yb == y] > 0).mean() * 100), float(x[yb == y].mean()), float(hd[(yb == y) & done].mean())] for y in np.unique(yb)}
    hb = [0, 5, 10, 20, 40, 60, 80, 120, 9999]; out["보유 기간별"] = [[f"{l + 1}~{h}거래일" if h < 9999 else "121거래일 이상", float(w.sum() / done.sum() * 100), float((x[w] > 0).mean() * 100), float(x[w].mean())] for l, h in zip(hb, hb[1:]) for w in [done & (hd > l) & (hd <= h)]]
    # 교체한 뒤: 새로 산 종목과 판 종목이 그 뒤 h거래일 동안 얼마나 올랐나(비용 전)
    Cf = pd.DataFrame(D.aclose).ffill().to_numpy(); w = done & (tr.new.to_numpy() >= 0); t1, old, new = tr.t_out.to_numpy()[w], tr.j.to_numpy()[w], tr.new.to_numpy()[w].astype(int); f = lambda j, h: (Cf[np.minimum(t1 + h, D.T - 1), j] / Cf[t1, j] - 1) * 100; out["교체 뒤"] = {}
    for h in (10, 20, 40, 60):
        for p, (l, u) in YR.items(): i = (t1 + h < D.T) & (y0[t1] >= l) & (y0[t1] < u); p1, p2 = f(new, h)[i], f(old, h)[i]; out["교체 뒤"][f"{h} {p}"] = [p1.mean(), p2.mean(), (p1 - p2).mean(), (p1 > p2).mean() * 100]
    ut, uj = np.unique(np.c_[tr.t_in, tr.j], axis=0).T; out["산 뒤 점수"] = dict(h=list(range(0, 121, 5)), 점수=[float(np.nanmean(H[np.minimum(ut + h - 1, D.T - 1), uj][(ut + 121 < D.T) & np.isfinite(D.aclose[np.minimum(ut + h - 1, D.T - 1), uj])]) * 100) for h in range(0, 121, 5)])
    s = tr.score.to_numpy()[w]; nr = tr["rank"].to_numpy(); key = {(k, j, t): v for k, j, t, v in zip(tr.acc, tr.j, tr.t_in, nr)}; ns = np.array([key[k, j, t] for k, j, t in zip(tr.acc.to_numpy()[w], new, t1)]); assert (ns > s + F.SWAP).all(); none = ~np.isfinite(R[t1 - 1, old]); i = (t1 + 40 < D.T)
    out["교체 구분"] = dict(점수없던비율=none.mean() * 100, 점수없던=float((f(new, 40) - f(old, 40))[i & none].mean()), 점수있던=float((f(new, 40) - f(old, 40))[i & ~none].mean()), 이익매도=float((x[w] > 0).mean() * 100), 이익매도평균=float(x[w][x[w] > 0].mean()), 손실매도평균=float(x[w][x[w] <= 0].mean()), 평균점수차=float((ns - s).mean() * 100))
    # 신호를 하나도 놓치지 않은 계좌
    S = F.candidates(D); e, r, top = F.account(D, S, H, *F.PERIODS["전체"]); v, P = e.to_numpy(), []; used = np.zeros(len(v), bool); pk = np.maximum.accumulate(v); dd = v / pk - 1
    while len(P) < 5:
        z = np.where(used, 0, dd); i = int(z.argmin()); s0 = int(np.flatnonzero(v[:i + 1] == pk[i])[-1]); up = np.flatnonzero(v[i:] >= pk[i]); s1 = i + int(up[0]) if len(up) else None; used[s0:(s1 or len(v)) + 1] = True; f = lambda m: float(D.index[m].reindex(ix).iloc[i] / D.index[m].reindex(ix).iloc[s0] * 100 - 100); P.append([str(ix[s0].date()), str(ix[i].date()), str(ix[s1].date()) if s1 else None, float(dd[i] * 100), i - s0, (s1 - i) if s1 else None, f("KOSDAQ"), f("KOSPI")])
    out["하락"] = P; cl = r.closed.to_numpy(bool); n = np.zeros(D.T + 2, int); np.add.at(n, r.t_in, 1); np.add.at(n, r.t_out + ~cl, -1); h = n.cumsum()[a:a + len(v)]; full = int(np.flatnonzero(h >= F.SLOTS)[0]) + 1; out["채우기"] = full; h = h[60:]
    cell = np.concatenate([np.c_[np.arange(p, q), np.full(q - p, j)] for p, q, j in zip(r.t_in, r.t_out, r.j)]); nos = ~np.isfinite(R[cell[:, 0], cell[:, 1]]); lowp = D.rawclose[cell[:, 0], cell[:, 1]] < F.FLOOR
    out["보유"] = dict(평균=h.mean(), 꽉참=(h == F.SLOTS).mean() * 100, 최소=int(h.min()), 주당매수=len(r) / (len(v) / 5), 매수있는날=len(np.unique(r.t_in)) / len(v) * 100, 점수없는날=nos.mean() * 100, 그중1000원미만=(lowp & nos).sum() / nos.sum() * 100, 최대비중=float(top.max() * 100), 최대비중날=str(ix[int(top.argmax())].date()), 회전=float(len(r) / (len(v) / 245) / F.SLOTS))
    # 저녁마다 다시 만든 할 일과 실제 거래가 같은지, 계획한 교체가 어떻게 끝났는지
    bought = set(zip(r.t_in.tolist(), r.j.tolist())); sold = {(int(t), int(j)): int(k) for t, j, k in zip(r.t_out[cl], r.j[cl], r.new[cl])}; cnt, per_day, wrong, stay = {}, [], 0, 0
    pin, pout = {(int(z.t_in), int(z.j)): z.px_in for z in r.itertuples()}, {(int(z.t_out), int(z.j)): z.px_out for z in r[cl].itertuples()}; cash, qty, fate = 1., {}, {}   # 살 현금이 있었는지도 거래 목록만으로 다시 계산한다
    for t in range(a, D.T - 1):
        held, k, plan, out_ = evening(D, S, H, r, t); done_ = [(int(S[1][i]), int(o)) for i, o in plan]; own, amt, ok, room = cash, v[t - a] / (F.SLOTS + F.SPARE), [], F.SLOTS - len(held)
        for o in out_:                                                    # 점수가 내내 없어 파는 종목
            hit = np.isfinite(D.aopen[t + 1, o]) and not D.pend[t + 1, o] and D.rawclose[t + 1, o] > D.base[t + 1, o] * (1 - D.lim[t + 1] + .005); wrong += hit != (sold.get((t + 1, int(o))) == -3); x = "점수 없음: " + ("팔기" if hit else "못 팜"); cnt[x] = cnt.get(x, 0) + 1
            if hit: cash += qty.pop(int(o)) * pout[t + 1, int(o)]; room += 1
        for j, o in done_:
            x = verdict(D, t + 1, j, o); x = "빈자리 없음" if x == "매수" and room < 1 else x; x = ("팔기만" if o >= 0 else "현금 부족") if x in ("교체", "매수") and own < amt * F.LEAST else x; ok.append(x); wrong += (x == "팔기만") != (sold.get((t + 1, o)) == -2); hit = (t + 1, j) in bought and (o < 0 or sold.get((t + 1, o)) == j); wrong += hit != (x in ("교체", "매수")); lab_ = x if o < 0 else f"교체: {x}"; cnt[lab_] = cnt.get(lab_, 0) + 1
            if x == "팔기만": cash += qty.pop(o) * pout[t + 1, o]
            if hit: m = min(amt, own); own -= m; room -= o < 0; cash += (qty.pop(o) * pout[t + 1, o] if o >= 0 else 0) - m; qty[j] = m / pin[t + 1, j]
        for (d, j), n_ in sold.items():                                   # 상장폐지로 정리한 돈은 다음 날부터 쓴다
            if d == t + 1 and n_ == -1: cash += qty.pop(j) * pout[d, j]
        fate[t] = ok; per_day.append(sum(x == "교체" for x in ok)); stay += len(k) - len(plan)
        wrong += len({j for j, _ in done_} & {j for q, j in bought if q == t + 1}) != sum(q == t + 1 for q, _ in bought)
    pd_ = np.bincount(per_day, minlength=5); out["계획"] = dict(결과=cnt, 어긋남=wrong, 하루교체=[float(z / len(per_day) * 100) for z in pd_], 남은신호=stay); assert wrong == 0, wrong
    cs = np.bincount(S[0][D.rawclose[S[0], S[1]] >= F.FLOOR], minlength=D.T)[a:a + len(v)]; out["후보"] = dict(평균=cs.mean(), 없는날=(cs == 0).mean() * 100, 중앙=float(np.median(cs)), 최대=int(cs.max()), 산비율=len(r) / cs.sum() * 100)
    r["ret"] = (r.px_out / r.px_in - 1) * 100; dt = lambda t: str(D.dates[t].date()); row = lambda z: [str(D.names[z.j]), str(D.tickers[z.j]), dt(z.t_in), dt(z.t_out) if z.closed else None, float(z.ret), int(z.t_out - z.t_in)]; q = r.sort_values("ret"); out["최악"] = [row(z) for z in q.head(8).itertuples()]; out["최고"] = [row(z) for z in q.tail(8)[::-1].itertuples()]
    vi, vo = D.val20[r.t_sig, r.j], D.val20[r.t_out, r.j]; rec = y0[r.t_in] >= 2022; ro = rec & cl; g = (r.px_out / r.px_in).to_numpy(); sh = lambda m, v, w, k=1.: [float((m * 1e4 / (F.SLOTS + F.SPARE) * (k if np.isscalar(k) else k[w]) > v[w] * p).mean() * 100) for p in (.001, .01, .05)]
    out["거래대금"] = dict(중앙=float(np.median(vi[rec]) / 1e8), 하위10=float(np.quantile(vi[rec], .1) / 1e8), 팔때중앙=float(np.median(vo[ro]) / 1e8), 팔때하위10=float(np.quantile(vo[ro], .1) / 1e8), 팔때3억미만=float((vo[ro] < MIN_VALUE).mean() * 100), 살때={str(m): sh(m, vi, rec) for m in (1000, 3000, 5000, 10000, 30000)}, 팔때={str(m): sh(m, vo, ro, g) for m in (1000, 3000, 5000, 10000, 30000)})
    # 하루 예시: 자리가 없는 저녁에 둘 이상을 바꾸기로 했고, 점수 차이가 모자란 신호도 있었던 가장 최근 날
    C, O = D.aclose, D.aopen; ex_ = None
    for t in range(D.T - 2, D.day("2023-01-02"), -1):
        held, k, plan, out_ = evening(D, S, H, r, t); ok = fate[t]
        if not out_ and len(held) == F.SLOTS and len(plan) >= 2 and "교체" in ok and len(k) > len(plan) and len(k) <= 8:
            pl = {int(i): (int(o), x) for (i, o), x in zip(plan, ok)}; wk = sorted((float(H[t, j]), int(j)) for j in held); info = {int(z.j): z for z in r[(r.t_in <= t) & (r.t_out > t)].itertuples()}
            ex_ = dict(날=dt(t), 다음날=dt(t + 1), 신호=[[str(D.names[y]), float(D.rawclose[t, y]), float((C[t, y] / D.ma250[t, y] - 1) * 100), float(D.val20[t, y] / D.mcap[t, y] * 100), float(S[2][i] * 100), float(D.rawopen[t + 1, y]), float((O[t + 1, y] / C[t, y] - 1) * 100), float(D.rawclose[t + 1, y]), str(D.names[pl[i][0]]) if int(i) in pl else None, float(H[t, pl[i][0]] * 100) if int(i) in pl else None, pl[i][1] if int(i) in pl else "점수 차이 부족"] for i in k for y in [S[1][i]]],
                       보유=[[str(D.names[j]), dt(info[j].t_in), int(t - info[j].t_in), float((C[t, j] * (1 - SLIP) * (1 - COMMISSION - D.tax[t]) / info[j].px_in - 1) * 100), h_ * 100, bool(np.isfinite(R[t, j]))] for h_, j in wk]); break
    out["하루"] = ex_; done = r[cl & (r.t_in >= D.day("2026-01-02")) & (r.new >= 0) & (r.t_out - r.t_in >= 15)]; out["예시"] = []
    for lab_, z, m in (("이익", done[done.ret > 0], out["거래"]["이익평균"]), ("손실", done[done.ret <= 0], out["거래"]["손실평균"])):
        y = z.iloc[int((z.ret - m).abs().argmin())]; j, t0, t1 = int(y.j), int(y.t_sig) - 120, min(int(y.t_out) + 15, D.T - 1); sl = slice(t0, t1 + 1); rd = lambda M_, d=1: [round(float(u), d) for u in M_[sl, j]]; f = D.rawclose[y.t_sig, j] / C[y.t_sig, j]; nw = r[(r.j == y.new) & (r.t_in == y.t_out)].iloc[0]
        out["예시"].append(dict(구분=lab_, 이름=str(D.names[j]), 코드=str(D.tickers[j]), 수익=float(y.ret), 점수=float(y["rank"] * 100), 팔때=float(y.score * 100), 새종목=str(D.names[int(y.new)]), 새점수=float(nw["rank"] * 100), 보유일=int(y.t_out - y.t_in), 신호=int(y.t_sig) - t0, 매수=int(y.t_in) - t0, 매도=int(y.t_out) - t0, t=[dt(u) for u in range(t0, t1 + 1)], c=rd(C * f), m=rd(D.ma250 * f), u=rd((D.ma250 + K * D.sd250) * f), s=[round(float(u) * 100, 1) if u == u else None for u in H[sl, j]], 없음=float((~np.isfinite(R[int(y.t_in):int(y.t_out), j])).mean() * 100), 신호종가=float(D.rawclose[y.t_sig, j]), 시가=float(D.rawopen[y.t_in, j]), 매수가=float(D.rawclose[y.t_in, j]), 매도가=float(D.rawclose[y.t_out, j]), 이격=float((C[y.t_sig, j] / D.ma250[y.t_sig, j] - 1) * 100), 회전율=float(D.val20[y.t_sig, j] / D.mcap[y.t_sig, j] * 100)))
    pkd = c["3차"]["2025":].idxmax(); f = lambda x: float(x.iloc[-1] / x[pkd] * 100 - 100); g = (c["3차"] / c["3차"].cummax())[pkd:]; out["지금"] = dict(고점=str(pkd.date()), 바닥=str(g.idxmin().date()), 바닥하락=float((g.min() - 1) * 100), 하락=f(c["3차"]), KOSPI=f(c.KOSPI), KOSDAQ=f(c.KOSDAQ))
    t = D.T - 1; val = v[-1]; u = r[~cl]; cash = {}; out["마지막날"] = [[str(D.names[z.j]), dt(z.t_in), int(t - z.t_in), float(z.ret), float(H[t, z.j] * 100), bool(np.isfinite(R[t, z.j])), float(D.val20[t, z.j] / 1e8)] for z in sorted(u.itertuples(), key=lambda z: H[t, z.j])]
    sj = np.unique(S[1][(S[0] >= a) & (D.rawclose[S[0], S[1]] >= F.FLOOR)]); gone = ~np.isfinite(D.rawclose[-1]); out["상폐"] = dict(신호종목=len(sj), 상폐신호=int(gone[sj].sum()), 거래종목=int(r.j.nunique()), 상폐거래종목=int(gone[r.j.unique()].sum()), 거래=len(r), 매도=int(cl.sum()), 청산=int((cl & (r.new == -1)).sum()), 팔기만=int((cl & (r.new == -2)).sum()), 점수없음=int((cl & (r.new == -3)).sum())); w = x_ = r.ret.to_numpy(); out["한계좌"] = dict(승률=float((w > 0).mean() * 100), 보유중앙=float(np.median((r.t_out - r.t_in)[cl])), 연수익=stats(e)["CAGR"])
    out["코스피 1위 제외"] = without_top(D, "2022-26"); save("accounts", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("월", "예시")}, ensure_ascii=False, default=lambda v: round(float(v), 3))[:14000]); print([{k: v for k, v in z.items() if k not in "tcmus"} for z in out["예시"]])


if __name__ == "__main__":
    what = sys.argv[1]; signals() if what == "signals" else accounts() if what == "accounts" else {"rules": rules, "lucky": lucky, "curves": curves}[what](int(sys.argv[2]))
