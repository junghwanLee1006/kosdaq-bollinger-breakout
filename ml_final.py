"""모델 6개 평균과 매수 한도(20일 평균 거래대금의 0.1%)를 넣은 전략의 결과. 인자: step | money | limit | model | fin | finmodel | finyear, 작업 수.
step: 하나씩 바꿨을 때의 변화(2013년 1,000만원 시작), money: 시작 자금과 종목 수별(2019년·2022년 시작), limit: 한도와 최소 거래대금별(2019년 시작), model: 학습 표본에 따른 흔들림(2019년 1,000만원 시작),
fin: 재무 지표를 넣기 전과 뒤, finmodel: 같은 비교를 모델 번호별로, finyear: 연도별 지표(2013년 1,000만원 시작). 이전 모델은 예전에 저장한 점수(cache/ml_single, cache/ml_price)가 있을 때만 비교한다."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_gap as G
from build_cache import CACHE, ML
from short_ml import SEEDS

warnings.filterwarnings("ignore")
RULE = {"매주 10종목, 하위 50%": (10, .5, True), "매주 10종목, 하위 30%": (10, .3, True), "매일 20종목, 하위 50%": (20, .5, False), "매주 20종목, 하위 50%": (20, .5, True), "매주 30종목, 하위 50%": (30, .5, True), "매주 40종목, 하위 50%": (40, .5, True)}
Y19, Y22 = "2018-12-28", "2021-12-30"                                       # 전년도 마지막 거래일에 결정해 다음 거래일부터 매매


def score(name):
    """None = 현재 모델 6개 평균, 숫자 묶음 = 그 번호의 모델만 평균, 폴더 이름(또는 (폴더 이름, 숫자 묶음)) = cache 안에 보관한 이전 점수."""
    if name is None: return None
    if name not in A._G:
        folder, seeds = (name, None) if isinstance(name, str) else name if isinstance(name[0], str) else ("", name); f = CACHE / folder if folder else ML
        A._G[name] = A.ranks([np.load(f / f"ml_score_{h}.npy") if seeds is None else np.mean([np.load(f / f"ml_score_{h}{s:03d}.npy") for s in seeds], 0) for h in (5, 10, 20)], np.load(f / "ml_tj.npy"), A._G["S"].C.shape)
    return name


def saved(name):
    """비교할 이전 점수가 보관되어 있는지. 새로 내려받은 폴더에는 없다."""
    f = name if isinstance(name, str) else name[0] if name and isinstance(name[0], str) else ""; return (CACHE / f).exists()


def cagr(e): return ((e[:, -1] / e[:, 0]) ** (245 / (e.shape[1] - 1)) - 1).mean() * 100 if e.shape[1] > 1 else np.nan


def twr(e, inv):
    """현금을 빼고 주식에 들어간 돈만의 연 수익률: 하루 손익 / (전날 투입액 + 그날 새로 넣은 돈)을 날마다 곱해 이어 붙인다."""
    new = np.maximum(-np.diff(e - inv, axis=1), 0); r = (np.diff(e, axis=1) / (inv[:, :-1] + new + 1e-12))[:, 10:]
    return (np.exp(np.log1p(r).mean(1) * 245) - 1).mean() * 100


def job(a):
    lab, rule, k, sc, kw = a; n, s, wk = RULE[rule]; D = A._G["D"]; kw = dict(cap=A.CAP, money=A.MONEY, seeds=6) | kw
    e, tr, s0 = A.run(names=n, sell=s, when=A._G["wd"][k] if wk else None, ticks=1, extra=.001, score=score(sc), **kw); b, z = max(D.day("2019-01-01") - 1 - s0, 0), max(D.day("2022-01-01") - 1 - s0, 0)
    q, i0, i1, j = tr[:, :4].astype(int).T; c = tr[:, 5]; inv = e - A._G["cash"]; hold = inv / e                 # 주식에 들어가 있는 돈(평가액)과 그 비중
    m = kw["money"]; buy, sel = c * m / np.maximum(D.value[i0, j], 1), c * (1 + tr[:, 4]) * m / np.maximum(D.value[i1, j], 1)
    r = dict(이름=lab, 방식=rule, k=k, 전=cagr(e[:, :b + 1]), 후=cagr(e[:, b:]), 전체=cagr(e), 누적2022후=(np.exp(np.log(e[:, -1] / e[:, z]).mean()) - 1) * 100, MDD=(e / np.maximum.accumulate(e, 1) - 1).min(1).mean() * 100, 최종=np.log(e[:, -1]).mean(), 주당주문=2 * len(tr) / e.shape[0] / ((e.shape[1] - 1) / 245) / 52)
    return r | dict(투입금수익=twr(e, inv), 투입금수익후=twr(e[:, b:], inv[:, b:]), 투입금만원=inv.mean() * m / 1e4, 연이익만원=(e[:, -1] - 1).mean() * m / 1e4 / ((e.shape[1] - 1) / 245), 주식비중=hold.mean() * 100, 주식비중2022후=hold[:, z:].mean() * 100, 한도걸림=(c * m > kw["cap"] * D.val20[i0 - 1, j] * .9999).mean() * 100 if kw["cap"] else 0., 매수5초과=(buy > .05).mean() * 100, 매도5초과=(sel > .05).mean() * 100, 매도20초과=(sel > .2).mean() * 100, 최저계좌=cagr(e[np.argmin(e[:, -1])][None]), curve=np.log(e).mean(0), s0=s0)


def boot(d, mon):
    """월 단위로 묶어 3개월 블록 부트스트랩: 연 초과수익, 90% 구간, 0 이하 확률."""
    x = pd.Series(d).groupby(mon).sum().to_numpy(); st = np.random.default_rng(0).integers(0, len(x), (5000, len(x) // 3 + 1)); w = x[(st[:, :, None] + np.arange(3)) % len(x)].reshape(5000, -1)[:, :len(x)].mean(1) * 1200
    return f"{x.mean() * 1200:.1f}%p/년, 90% 구간 {np.quantile(w, .05):.1f}~{np.quantile(w, .95):.1f}, 0 이하 확률 {(w <= 0).mean():.2f}"


def stats(e, yr):
    """잔고(계좌 × 날짜, 첫 열은 시작)를 연도별 수익률, 최대 하락, 변동성, 샤프지수(무위험 수익률 0)로. 수익률은 계좌의 기하평균, 나머지는 계좌별 값의 평균."""
    o = {}
    for y in np.unique(yr):
        k = np.flatnonzero(yr == y); x = e[:, max(k[0] - 1, 0):k[-1] + 1]; d = x[:, 1:] / x[:, :-1] - 1; sd = d.std(1)
        o[y] = dict(수익률=(np.exp(np.log(x[:, -1] / x[:, 0]).mean()) - 1) * 100, 최대하락=(x / np.maximum.accumulate(x, 1) - 1).min(1).mean() * 100, 변동성=sd.mean() * 245 ** .5 * 100, 샤프=(d.mean(1) / sd).mean() * 245 ** .5)
    return o


def yearly(a):
    """2013년에 1,000만원으로 시작한 계좌의 연도별 지표. 거래 지표는 판 해를 기준으로 한다."""
    lab, rule, k, sc = a; n, s, _ = RULE[rule]; D = A._G["D"]; e, tr, s0 = A.run(names=n, sell=s, when=A._G["wd"][k], ticks=1, extra=.001, score=score(sc), seeds=6)
    yr = D.dates[s0:].year.to_numpy(); hold = (1 - A._G["cash"] / e).mean(0); b, z = (D.dates[tr[:, c].astype(int)].year.to_numpy() for c in (1, 2)); o = stats(e, yr)
    for y, r in o.items(): t = tr[z == y, 4]; r |= dict(승률=(t > 0).mean() * 100, 거래당=t.mean() * 100, 주당주문=((b == y).sum() + len(t)) / len(e) / ((yr == y).sum() / 245 * 52), 주식비중=hold[yr == y].mean() * 100)
    return pd.DataFrame(o).T.rename_axis("연도").reset_index().assign(전략=f"{rule[3:7]} {lab}")


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40); what = sys.argv[1]; r3 = list(RULE)[:3]; ks = lambda r: range(5) if RULE[r][2] else (0,)
    if what == "step": T = [(n, r, k, sc, kw) for n, sc, kw in (("이전", "ml_single", dict(cap=None)), ("모델 평균", None, dict(cap=None)), ("모델 평균 + 한도 1%", None, dict(cap=.01)), ("모델 평균 + 한도 0.1%", None, {})) for r in r3 for k in ks(r)]
    if what == "money": T = [(f"{int(y[:4]) + 1}년 시작, {m / 1e4:,.0f}만", r, k, None, dict(start=y, money=m, seeds=4)) for y, M in ((Y19, (3e6, 5e6, 1e7, 2e7, 3e7, 5e7)), (Y22, (5e6, 1e7, 3e7))) for m in M for r in list(RULE) if RULE[r][2] for k in range(5)]
    if what == "limit":
        T = [(f"한도 {'없음' if c is None else f'{c * 100:g}%'}, {m / 1e4:,.0f}만", r3[0], k, None, dict(start=Y19, money=m, cap=c, seeds=4)) for c in (.001, .003, .005, .01, None) for m in (5e6, 1e7, 3e7) for k in range(5)]
        T += [(f"한도 0.1%, 거래대금 {lo / 1e8:.0f}억 이상, {m / 1e4:,.0f}만", r, k, None, dict(start=Y19, money=m, lo=lo, seeds=4)) for lo in (5e8, 1e9, 2e9) for m in (1e7, 3e7) for r in (r3[0], "매주 20종목, 하위 50%") for k in range(5)]
    if what == "model": S = tuple(SEEDS); T = [(n + x, r, k, sc, dict(start=Y19, seeds=4) | kw) for x, kw in ((", 한도 없음", dict(cap=None)), (", 한도 0.1%", {})) for n, sc in [("이전 모델", "ml_single")] + [(f"모델 {s}번만", (s,)) for s in S] + [("1~3번 평균", S[:3]), ("4~6번 평균", S[3:]), ("6개 평균", None)] for r in r3[:2] for k in range(5)]
    if what == "fin": T = [(f"{n}, {y0}년 시작, {m / 1e4:,.0f}만", r, k, sc, dict(start=y, money=m, seeds=4)) for y0, y in ((2013, "2013-01-10"), (2019, Y19), (2022, Y22)) for m in (5e6, 1e7, 3e7) for r in (r3[0], "매주 20종목, 하위 50%") for n, sc in (("가격만", "ml_price"), ("재무 추가", None)) for k in range(5)]
    if what == "finmodel": T = [(f"{n} 모델 {s}번, {y0}년 시작", r, k, sc, dict(start=y, seeds=3)) for y0, y in ((2019, Y19), (2022, Y22)) for r in (r3[0], "매주 20종목, 하위 50%") for s in SEEDS for n, sc in (("가격만", ("ml_price", (s,))), ("재무 추가", (s,))) for k in range(5)]
    if what == "finyear":
        T = [(n, r, k, sc) for r in (r3[0], "매주 20종목, 하위 50%") for n, sc in (("가격만", "ml_price"), ("재무 추가", None)) for k in range(5) if saved(sc)]
        with ProcessPoolExecutor(int(sys.argv[2]), initializer=G.init) as ex: r = pd.concat(ex.map(yearly, T))
        f = lambda x: pd.Series({c: (np.exp(np.log1p(x[c] / 100).mean()) - 1) * 100 if c == "수익률" else x[c].mean() for c in x if c not in ("전략", "연도")}); r = r.groupby(["전략", "연도"], sort=False)[[c for c in r if c not in ("전략", "연도")]].apply(f); D = A.Short().D; s0 = D.day("2013-01-10")
        for n, i in (("코스피", "KOSPI"), ("코스닥", "KOSDAQ")): x = pd.DataFrame(stats(D.index[i].ffill().to_numpy()[None, s0:], D.dates[s0:].year.to_numpy())).T; x.index = pd.MultiIndex.from_product([[n], x.index], names=["전략", "연도"]); r = pd.concat([r, x])
        r.round(2).to_csv("results_ml_fin_yearly.csv", encoding="utf-8-sig")
        for c in r: print("==", c); print(r[c].unstack(0)[list(dict.fromkeys(r.index.get_level_values(0)))].dropna(axis=1, how="all").round(1).to_string())
        sys.exit()
    T = [x for x in T if saved(x[3])]
    with ProcessPoolExecutor(int(sys.argv[2]), initializer=G.init) as ex: r = pd.DataFrame(ex.map(job, T, chunksize=2))
    g = r.groupby(["이름", "방식"], sort=False); o = g.mean(numeric_only=True).drop(columns=["k", "s0"]); o["최종배수"] = np.exp(o.pop("최종")); o["후최저요일"], o["후최고요일"] = g.후.min(), g.후.max(); print(o.round(1).to_string()); o.round(3).to_csv(f"results_ml_final_{what}.csv", encoding="utf-8-sig")
    D = A.Short().D
    for (n, m), x in g:
        if what in ("model", "limit", "finmodel") or (what == "money" and not n.endswith((" 500만", " 1,000만"))): continue
        c = np.mean([np.diff(v) for v in x.curve], 0); s0 = x.s0.iloc[0]; dt = D.dates[s0 + 1:]
        for y in ("2019", "2022") if what == "step" else (str(dt[0].year),):
            w = dt >= y; mon = pd.factorize(dt[w].to_period("M"))[0]; print(f"{n} | {m} | {y}년 이후", " | ".join(f"{i} 대비 {boot((c - np.diff(np.log(D.index[i].ffill().to_numpy()[s0:])))[w], mon)}" for i in ("KOSPI", "KOSDAQ")))
    if what in ("fin", "finmodel"):                                        # 같은 조건에서 재무 지표를 넣은 계좌 - 넣지 않은 계좌
        mean = {q: (np.mean([np.diff(v) for v in x.curve], 0), x.s0.iloc[0]) for q, x in g}
        for (n, m), (c, s0) in mean.items():
            if n.startswith("재무") and (z := mean.get((n.replace("재무 추가", "가격만", 1), m))): print(f"재무 추가 효과 | {n[5:].strip(' ,')} | {m} | {boot(c - z[0], pd.factorize(D.dates[s0 + 1:].to_period('M'))[0])}")
