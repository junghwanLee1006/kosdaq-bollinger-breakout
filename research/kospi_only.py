"""3차 전략의 규칙을 그대로 두고 사는 시장만 코스피로 바꾸면 어떻게 되는가(2026-12-30). 모델은 원래 두 시장 종목을 함께 배우고 점수도 함께 매기므로 다시 학습할 것이 없다.
실행: python research/kospi_only.py quick 0 | quick 0.3   계좌 60개로 시장 세 가지를 견준다(신호를 모두 봄 | 30% 놓침)
      python research/kospi_only.py signals               신호 자체가 얼마나 벌었는지. 계좌의 운이 섞이지 않는다
      python research/kospi_only.py years                 연도별 수익률, 크게 번 종목을 뺀 결과, 두 시장에 반씩 넣은 계좌, 우연일 확률(계좌 60개, 30% 놓침)
      python research/kospi_only.py tune                  코스피에서 규칙의 숫자를 하나씩 바꾼다(계좌 60개, 30% 놓침)
      python research/kospi_only.py why                   코스피의 신호가 왜 약한지: 회사 크기, 변동성, 크게 오르는 종목의 비율, 모델 점수의 예측력
기준(돌리기 전에 정했다): 코스피만이 compare.py의 기준(두 기간 이상 1%p 넘게 낫고 0.5%p 넘게 나쁜 기간이 없음, 또는 최대 하락이 모두 줄고 수익이 1%p 넘게 나빠지지 않음)을 두 표 모두에서 채우고,
  신호의 20거래일 초과수익도 0보다 뚜렷하게(오차의 2배 넘게) 커야 시장을 바꾸자고 한다.
상단선 1.65, 이격 27%, 회전율 4.3%는 코스닥을 보고 정한 숫자다. 그래서 코스피가 조금 불리한 비교다.
  tune은 숫자를 코스피에 맞춰 고르려는 것이 아니다. 가장 좋게 나온 것을 골라도 코스닥에 못 미치면 숫자 탓이 아니라고 본다.
결과(2026-12-30, 자료는 2026-12-07까지): 탈락. 코스닥만을 그대로 둔다.
  quick:   코스피만은 연 8.7/6.2/3.2%(2013-18/2019-26/2022-26, 30% 놓침), 코스닥만은 19.0/22.3/18.9%다. 신호를 모두 보면 9.9/5.7/3.0% 대 21.1/25.5/21.9%다. 두 시장 모두 사면 14.7/10.6/6.1%로 그 사이다
  signals: 신호 뒤 20거래일 초과수익이 코스피 0.5%(오차 0.2), 코스닥 1.5%(0.2)다. 효과는 코스피에도 있지만 3분의 1이라 사고파는 비용(약 0.6~0.7%)을 넘지 못한다. 점수가 높을수록 나은 것은 코스피도 같다
  tune:    숫자를 하나씩 바꾼 열두 가지 가운데 가장 나은 것(상단선 1.3)도 10.8/9.2/4.7%다. 숫자가 코스닥에 맞춰져 있어서 생긴 차이가 아니다
  years:   14년 가운데 코스피만이 나은 해는 2013, 2014, 2024, 2025년뿐이다. 코스닥에서 크게 번 3종목을 빼도 16.5/15.8/8.8%로 아무것도 빼지 않은 코스피보다 높다
           반씩 넣어도 최대 하락이 줄지 않는다(-42%). 두 계좌의 월 수익률 상관이 0.72다
  why:     이기는 비율은 비슷한데(46.5% 대 48.5%) 크게 오르는 종목이 적다. +30% 넘은 거래가 코스피 3.4%, 코스닥 5.8%다. 상위 5% 거래를 빼면 거래당 수익이 코스닥도 0%, 코스피는 -0.7%다
           40거래일 초과수익은 코스피 0.7%, 코스닥 2.75%다. 코스피 신호의 28%가 시총 2조 원 이상인데 초과수익이 0이다. 시총 구성을 코스닥과 같게 맞추면 1.4%로 올라 차이의 3분의 1쯤을 설명한다. 변동성은 설명하지 못한다(0.6%)
           모델 점수의 순위 상관도 코스피 0.101, 코스닥 0.132다. 나머지 차이의 까닭은 이 자료로 가려내지 못했다. 학습 표본은 코스닥 60%, 코스피 40%이고 시장 구분도 지표로 들어간다
  읽을 때: 코스닥은 규칙을 고를 때 본 시장이고 코스피는 아니다. 코스닥 성적에는 고른 덕이 얼마쯤 섞여 있을 수 있다"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _root
import compare as K
import final_strategy3 as F
from final2_doc_data import boot
from final_strategy import MIN_PRICE, MIN_VALUE
from build_cache import TRIALS
from engine import stats

M, WORK = ("코스닥만(지금)", "코스피만", "두 시장 모두"), 5
_X = {}


def init(tags): K.init("idea_example", tags); _X.update(kq=K._G["D"].kosdaq, wide={})


def market(m):
    """compare.py가 신호를 고를 때 보는 시장 표시를 바꾼다. 계좌와 점수는 시장을 보지 않는다."""
    D, kq = K._G["D"], _X["kq"]; D.kosdaq = {M[0]: kq, M[1]: ~kq, M[2]: np.ones_like(kq)}[m]; K._G.pop("wide", None)
    if m in _X["wide"]: K._G["wide"] = _X["wide"][m]
    else: K.signals(K.BASE, 1.65, .27, .043); _X["wide"][m] = K._G["wide"]


def pool(tags, n=WORK): return ProcessPoolExecutor(n, initializer=init, initargs=(tags,))
def setup(): D = F.Data(); return D, K.ready(D, {K.BASE: {}})


def job(a):
    m, per, seeds, drop, lab = a; market(m); D, o = K._G["D"], []
    for k in seeds:
        e, r = K.run(K.BASE, per, k, drop); q = stats(e); g = r.px_out / r.px_in - 1
        o.append({"시장": m + lab, "기간": per, "계좌": k, "연수익": q["CAGR"], "최대하락": q["MDD"], "샤프": q["Sharpe"], "승률": (g > 0).mean() * 100, "거래손익": g.mean() * 100, "보유일": (r.t_out - r.t_in).mean(), "주당매수": len(r) / len(e) * 5, "보유종목": (r.t_out - r.t_in).sum() / len(e), "거래대금(억)": np.median(D.val20[r.t_in - 1, r.j]) / 1e8, "시총(억)": np.median(D.mcap[r.t_in - 1, r.j]) / 1e8})
    return o


def frame(ex, J): return pd.DataFrame([x for o in ex.map(job, J) for x in o])
def wide(d, cols=("연수익", "최대하락", "샤프")): t = d.groupby(["시장", "기간"], sort=False)[list(cols)].mean().unstack("기간"); return t.round({c: 2 if c[0] == "샤프" else 1 for c in t}).reindex(d.시장.drop_duplicates()).to_string()


def quick(skip="0.3"):
    os.environ["COMPARE_SKIP"] = skip; D, tags = setup()
    with pool(tags) as ex: d = frame(ex, [(m, p, s, None, "") for m in M for p in K.PS for s in K.parts(60)])
    print(f"[신호를 {'모두 봄' if skip == '0' else '30% 놓침'}, 계좌 60개]\n" + wide(d)); print(d[d.기간 != "2022-26"].groupby("시장", sort=False)[["승률", "거래손익", "보유일", "주당매수", "보유종목", "거래대금(억)", "시총(억)"]].mean().round(1).to_string())
    print("판정", {m: K.verdict(d.rename(columns={"시장": "규칙"}).replace({"규칙": {M[0]: K.BASE}}), m) for m in M[1:]}, "| 지수", {p: {n: round(float(stats(D.index[n].loc[a:b].dropna())["CAGR"]), 1) for n in ("KOSPI", "KOSDAQ")} for p in K.PS for a, b in [F.PERIODS[p]]})


def signals():
    D = F.Data(); C = pd.DataFrame(D.aclose).ffill().to_numpy(); R = np.load(next(K.CACHE.glob("compare_base*_0.npy")), mmap_mode="r"); up = D.aclose > D.ma250 + 1.65 * D.sd250; ok = D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE); sd = pd.DataFrame(C).pct_change(fill_method=None).rolling(60, min_periods=40).std().to_numpy() * 100
    with np.errstate(all="ignore"): z = ok & up & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043)
    z[1:] &= (D.aclose <= D.ma250 + 1.65 * D.sd250)[:-1]; a = D.day("2013-01-10"); z[:a] = False; y = D.dates.year.to_numpy(); P = {"2013-26": (2013, 2027), "13-18": (2013, 2019), "19-26": (2019, 2027), "22-26": (2022, 2027)}; o, s = [], []
    print("시장 이름표가 둘뿐인지", {n: int((ok & k)[-1].sum()) for n, k in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq))})
    for n, k in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        t, j = np.nonzero(z & k); r = R[t, j]; w = np.isfinite(r); t, j, r = t[w], j[w], r[w]; s.append(dict(시장=n, 대상종목=(ok & k)[a:].sum(1).mean(), 하루신호=len(t) / (D.T - a), 점수=np.median(r) * 100, 점수40미만=(r < .4).mean() * 100, 변동성=np.nanmedian(sd[t, j]), 거래대금억=np.median(D.val20[t, j]) / 1e8, 시총억=np.median(D.mcap[t, j]) / 1e8))
        for h in (20, 40):
            f = np.full(C.shape, np.nan); f[:D.T - h - 1] = C[h + 1:] / C[1:D.T - h] - 1; g = np.nanmean(np.where(ok & k, f, np.nan), 1); x, v = (f[t, j] - g[t]) * 100, f[t, j] * 100; ym = y[t] * 12 + D.dates.month.to_numpy()[t]
            for lab, q in (("모든 신호", r >= 0), ("40점 미만", r < .4), ("40~70점", (r >= .4) & (r < .7)), ("70점 이상", r >= .7)):
                e = dict(시장=n, 거래일=h, 신호=lab)
                for p, (b, c) in P.items():
                    u = q & np.isfinite(x) & (y[t] >= b) & (y[t] < c); G = pd.DataFrame(dict(m=ym[u], x=x[u] - x[u].mean())).groupby("m").x.sum(); e[f"초과 {p}"] = f"{x[u].mean():.1f}±{(G ** 2).sum() ** .5 / u.sum():.1f}"; e[f"그냥 {p}"] = round(v[u].mean(), 1)
                o.append(e)
    print(pd.DataFrame(s).round(1).to_string(index=False)); o = pd.DataFrame(o); print("\n산 다음 수익률(%). 초과: 같은 시장 거래 대상 평균과의 차이 ± 달마다 묶은 오차, 그냥: 빼지 않은 값. 비용 전이다"); print(o[["시장", "거래일", "신호", *[f"초과 {p}" for p in P], *[f"그냥 {p}" for p in P]]].to_string(index=False))


def gains(a): m, per, seeds = a; market(m); return m, per, pd.concat([r.assign(g=r.px_out / r.px_in - 1) for r in (K.run(K.BASE, per, k)[1] for k in seeds)]).groupby("j").g.sum()
def curve(a): m, seeds = a; market(m); return m, np.array([K.run(K.BASE, "전체", k)[0].to_numpy() for k in seeds])


TUNE = {"그대로": {}, "상단선 1.3": dict(signal=dict(k=1.3)), "상단선 2.0": dict(signal=dict(k=2.)), "이격 15%": dict(signal=dict(gap=.15)), "이격 20%": dict(signal=dict(gap=.2)), "이격 40%": dict(signal=dict(gap=.4)), "회전율 2%": dict(signal=dict(turn=.02)), "회전율 제한 없음": dict(signal=dict(turn=9.)),
        "40점 규칙 없음": dict(low=0.), "60점 미만은 안 삼": dict(low=.6), "70점 미만은 안 삼": dict(low=.7), "교체 차이 10점": dict(swap=.1), "교체 차이 30점": dict(swap=.3)}


def tuned(a): n, per, seeds = a; K._G["ideas"][K.BASE] = TUNE[n]; o = job((M[1], per, seeds, None, "")); K._G["ideas"][K.BASE] = {}; return [x | {"시장": "코스피, " + n} for x in o]


def tune():
    os.environ["COMPARE_SKIP"] = "0.3"; D, tags = setup()
    with pool(tags, 8) as ex: print(wide(pd.DataFrame([x for o in ex.map(tuned, [(n, p, s) for n in TUNE for p in K.PS for s in K.parts(60)]) for x in o])))


def years():
    os.environ["COMPARE_SKIP"] = "0.3"; D, tags = setup(); two = M[:2]
    with pool(tags, 6) as ex:
        T, E = {}, {}
        for m, p, g in ex.map(gains, [(m, p, s) for m in two for p in K.PS for s in K.parts(60)]): T[m, p] = T.get((m, p), pd.Series(dtype=float)).add(g, fill_value=0)
        T = {k: g.sort_values(ascending=False).index[:3].astype(int).tolist() for k, g in T.items()}; print("\n크게 번 종목", {f"{m} {p}": [str(D.names[j]) for j in v] for (m, p), v in T.items()}); print(wide(frame(ex, [(m, p, s, T[m, p][:c], f", 상위 {c}종목 뺌") for c in (1, 3) for m in two for p in K.PS for s in K.parts(60)]), ("연수익", "최대하락")))
        for m, c in ex.map(curve, [(m, s) for m in two for s in K.parts(60)]): E.setdefault(m, []).append(c)
    a, b = F.PERIODS["전체"]; i = D.dates[D.day(a):D.day(b, "right")]; E = {m: np.vstack(c) for m, c in E.items()}; q = {m: pd.DataFrame(c.T, i) for m, c in E.items()}
    r = {m: x.pct_change().fillna(0) for m, x in q.items()}; y0 = i.year.to_numpy(); mix = pd.DataFrame(0., i, q[M[0]].columns)
    for y in np.unique(y0): w = y0 == y; mix[w] = ((1 + r[M[0]][w]).cumprod() + (1 + r[M[1]][w]).cumprod()) / 2                       # 해마다 첫날 반씩 다시 나눈다
    last = mix.groupby(y0).last().shift(1).fillna(1.).cumprod(); q["반씩"] = mix * last.reindex(y0).to_numpy()
    s = lambda e, p: pd.DataFrame([stats(e[k].loc[p[0]:p[1]]) for k in e]).mean(); print("\n한 번에 굴린 계좌를 기간으로 자른 값"); print(pd.DataFrame({(p, c): {m: s(e, F.PERIODS[p])[k] for m, e in q.items()} for p in ("전체", *K.PS) for c, k in (("연수익", "CAGR"), ("하락", "MDD"), ("샤프", "Sharpe"))}).round(2).to_string())
    f = lambda e: e.resample("YE").last().pipe(lambda v: (v / v.shift(1).fillna(e.iloc[0]) - 1) * 100); Y = pd.DataFrame({m: f(e).mean(axis=1) for m, e in q.items()} | {n: f(D.index[k].ffill().reindex(i)) for n, k in (("코스닥 지수", "KOSDAQ"), ("코스피 지수", "KOSPI"))}); Y.index = Y.index.year; print("\n연도별 수익률(%)\n" + Y.round(1).to_string()); Y.round(2).to_csv(TRIALS / "results_kospi_only_years.csv", encoding="utf-8-sig")
    m = {k: np.log(e.mean(axis=1).resample("ME").last()).diff().dropna() for k, e in q.items()}; ko = np.log(D.index["KOSPI"].ffill().reindex(i).resample("ME").last()).diff().dropna(); print("\n월 수익률의 상관", round(m[M[0]].corr(m[M[1]]), 2)); print(pd.DataFrame({n: {y + "년부터": round(boot(v[y:])[3] * 100) for y in ("2013", "2019", "2022")} for n, v in {"코스피만이 코스닥만보다 낫지 않을 확률%": m[M[1]] - m[M[0]], "코스피만이 코스피 지수보다 낫지 않을 확률%": m[M[1]] - ko, "반씩이 코스닥만보다 낫지 않을 확률%": m["반씩"] - m[M[0]]}.items()}).T.to_string())


def trades(a): m, seeds = a; market(m); return pd.concat([K.run(K.BASE, "전체", k)[1].assign(시장=m) for k in seeds])


def why():
    os.environ["COMPARE_SKIP"] = "0.3"; D, tags = setup()
    with pool(tags, 6) as ex: r = pd.concat(ex.map(trades, [(m, s) for m in M[:2] for s in K.parts(60)]))
    g = (r.px_out / r.px_in - 1) * 100; q = r.assign(g=g).groupby("시장", sort=False).g; f = lambda c: q.apply(c).round(1); print("[계좌 60개의 거래. 비용을 뺀 값]"); print(pd.DataFrame({"거래당%": f(np.mean), "가운데 거래%": f(np.median), "이긴 비율%": f(lambda v: (v > 0).mean() * 100), "이긴 거래 평균%": f(lambda v: v[v > 0].mean()), "진 거래 평균%": f(lambda v: v[v <= 0].mean()), "+30% 넘은 거래%": f(lambda v: (v > 30).mean() * 100), "-15% 밑 거래%": f(lambda v: (v < -15).mean() * 100), "상위 5% 거래를 뺀 평균%": f(lambda v: v[v < v.quantile(.95)].mean())}).to_string())
    C = pd.DataFrame(D.aclose).ffill().to_numpy(); R = np.load(next(K.CACHE.glob("compare_base*_0.npy")), mmap_mode="r"); B = D.ma250 + 1.65 * D.sd250; ok = D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE); sd = pd.DataFrame(C).pct_change(fill_method=None).rolling(60, min_periods=40).std().to_numpy() * 100; a, h = D.day("2013-01-10"), 40
    with np.errstate(all="ignore"): z = ok & (D.aclose > B) & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043)
    z[1:] &= (D.aclose <= B)[:-1]; z[:a] = False; fw = {n: np.full(C.shape, np.nan) for n in (20, 40)}
    for n, x in fw.items(): x[:D.T - n - 1] = C[n + 1:] / C[1:D.T - n] - 1
    P = []
    for n, k in (("코스닥", D.kosdaq), ("코스피", ~D.kosdaq)):
        t, j = np.nonzero(z & k); w = np.isfinite(R[t, j]) & np.isfinite(fw[40][t, j]); t, j = t[w], j[w]; o = dict(시장=n, t=t, 달=D.dates.year.to_numpy()[t] * 12 + D.dates.month.to_numpy()[t], 점수=R[t, j], 시총=D.mcap[t, j] / 1e8, 변동성=sd[t, j], 이름=D.names[j], 신호다음날=(C[np.minimum(t + 1, D.T - 1), j] / C[t, j] - 1) * 100)
        for x in (20, 40): b = np.nanmean(np.where(ok & k, fw[x], np.nan), 1); al = np.nanmean(np.where(ok, fw[x], np.nan), 1); o |= {f"수익{x}": fw[x][t, j] * 100, f"초과{x}": (fw[x][t, j] - b[t]) * 100, f"평균{x}": b[t] * 100, f"전체대비{x}": (fw[x][t, j] - al[t]) * 100}
        P.append(pd.DataFrame(o))
        u = [pd.DataFrame(dict(a=R[s][m], b=fw[20][s][m])).corr("spearman").iloc[0, 1] for s in range(a, D.T - 22, 5) for m in [ok[s] & k[s] & np.isfinite(R[s]) & np.isfinite(fw[20][s])]]; e = [pd.DataFrame(dict(a=R[s][m], b=fw[20][s][m])).pipe(lambda v: (v.b[v.a >= v.a.quantile(.9)].mean() - v.b.mean(), v.b[v.a <= v.a.quantile(.1)].mean() - v.b.mean())) for s in range(a, D.T - 22, 5) for m in [ok[s] & k[s] & np.isfinite(R[s]) & np.isfinite(fw[20][s])]]; print(n, "거래 대상 전체에서 모델 점수의 순위 상관(20일)", round(float(np.mean(u)), 3), "| 시장 안 상위 10%, 하위 10%의 초과수익%", (np.mean(e, 0) * 100).round(1))
    d = pd.concat(P, ignore_index=True); v = d.groupby("시장", sort=False); print("\n[매수 신호. 다음 날 종가부터, 비용 전]"); print(pd.DataFrame({**{c: v[c].mean() for c in ("신호다음날", "평균20", "수익20", "초과20", "전체대비20", "평균40", "수익40", "초과40", "전체대비40")}, "40일 가운데값": v.수익40.median(), "40일 +30% 넘음%": v.수익40.apply(lambda x: (x > 30).mean() * 100), "40일 -15% 밑%": v.수익40.apply(lambda x: (x < -15).mean() * 100), "초과40÷변동성": v.초과40.mean() / v.변동성.mean()}).round(2).T.to_string())
    er = lambda x: (x.assign(e=x.초과40 - x.초과40.mean()).groupby("달").e.sum() ** 2).sum() ** .5 / len(x); T = lambda c, e, L: print(f"\n[{c}마다 40거래일 초과수익%]\n" + d.assign(q=pd.cut(d[c], e, labels=L)).groupby(["q", "시장"], observed=True, sort=True).apply(lambda x: pd.Series({"비중%": len(x) / (d.시장 == x.name[1]).sum() * 100, "초과40": x.초과40.mean(), "오차": er(x), "+30% 넘음%": (x.수익40 > 30).mean() * 100}), include_groups=False).round(1).unstack("시장").to_string())
    T("시총", (0, 1000, 2000, 5000, 20000, 1e9), ["1천억 미만", "1~2천억", "2~5천억", "5천억~2조", "2조 이상"]); T("변동성", (0, 1.5, 2, 2.5, 3.2, 99), ["1.5% 미만", "1.5~2%", "2~2.5%", "2.5~3.2%", "3.2% 이상"])
    x, y = d[d.시장 == "코스닥"], d[d.시장 == "코스피"]; c = [("시총", (0, 1000, 2000, 5000, 20000, 1e9)), ("변동성", (0, 1.5, 2, 2.5, 3.2, 99))]; key = lambda f, cs: sum(pd.cut(f[n], e, labels=False).fillna(0).astype(int) * 10 ** i for i, (n, e) in enumerate(cs))
    for lab, cs in (("시총", c[:1]), ("변동성", c[1:]), ("시총과 변동성", c)): kx, ky = key(x, cs), key(y, cs); w = kx.value_counts(normalize=True); m = y.groupby(ky).초과40.mean(); w = w[w.index.isin(m.index)]; print(f"코스피 신호의 {lab} 구성을 코스닥과 같게 맞추면 40일 초과수익", round(float((w * m.reindex(w.index)).sum() / w.sum()), 2))
    fin = y.이름.astype(str).str.contains("홀딩스|지주|금융|은행|증권|보험|화재|생명|캐피탈|우$|가스|전력"); print("\n코스피 신호 가운데 지주·금융·가스·전력(이름으로 가름)", round(fin.mean() * 100), "% | 40일 초과수익", round(y.초과40[fin].mean(), 2), "| 나머지", round(y.초과40[~fin].mean(), 2))


if __name__ == "__main__": pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); globals()[sys.argv[1]](*sys.argv[2:])
