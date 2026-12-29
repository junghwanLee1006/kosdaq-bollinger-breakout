"""발견 구간에서 진입 규칙을 자동으로 찾고, 검증 구간과 연도별 전진분석으로 평가한다.

목표값은 '같은 달·같은 시장 돌파 종목 평균 대비 60일 수익률'이다. 시장 상황 변수는 독립된 사건이 몇 번뿐이라
과최적화되므로(--with-market으로 재현 가능: 코스닥 발견 +8.0% -> 검증 -2.4%) 종목 고유 특징만 쓴다."""
import _root
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from winners_losers import MKT, STOCK, ic, load

# 거래대금·주가가 낮을수록 좋다는 결과는 체결 비용 가정에 민감하므로 규칙 후보에서 뺀다
FEATS = [f for f in STOCK if f not in ("거래대금(20일)", "주가", "당일회전율")]
if "--with-market" in sys.argv:
    FEATS += MKT
MAX_RULES, MIN_PER_YEAR, CAP = 4, 100, 1.0


def nice(v):
    return float(f"{v:.2g}")


def candidates(d):
    C = []
    for f in FEATS:
        for v in {nice(q) for q in np.nanquantile(d[f], np.arange(.1, .95, .1))}:
            C += [(f, "<", v), (f, ">", v)]
    return C


def mask(d, rule):
    m = np.ones(len(d), bool)
    for f, op, v in rule:
        m &= (d[f] < v).to_numpy() if op == "<" else (d[f] > v).to_numpy()
    return m


def score(M, r, H):
    """월 단위로 묶은 평균/표준오차(t값)와 평균. M: 규칙 x 표본"""
    n = M.sum(1)
    S, C = (M * r) @ H, M.astype(np.float32) @ H
    mu = S.sum(1) / np.maximum(n, 1)
    se = np.sqrt(((S - mu[:, None] * C) ** 2).sum(1)) / np.maximum(n, 1)
    return mu, mu / np.maximum(se, 1e-9), n


def search(d):
    """전진 선택: 매번 t값을 가장 높이는 조건을 추가. 앞/뒤 절반에서 모두 평균이 좋아져야 채택."""
    r = d.ret60.clip(upper=CAP)                            # 소수의 대박에 규칙이 끌려가지 않게 상한
    mon = pd.factorize(d.date.dt.to_period("M"))[0]
    if "--with-market" not in sys.argv:
        r = r - r.groupby(mon).transform("mean")
    r = r.to_numpy(np.float32)
    H = np.eye(mon.max() + 1, dtype=np.float32)[mon]
    half = (d.date < d.date.min() + (d.date.max() - d.date.min()) / 2).to_numpy()
    yrs = (d.date.max() - d.date.min()).days / 365.25
    C = candidates(d)
    A = np.stack([mask(d, [c]) for c in C])
    rule, cur = [], np.ones(len(d), bool)
    mu0, t0 = 0.0, 0.0
    trace = [("없음", mu0 * 100, t0, len(d))]
    for _ in range(MAX_RULES):
        M = A & cur
        mu, t, n = score(M, r, H)
        ok = (n >= MIN_PER_YEAR * yrs) & (t > t0 + .2) & (mu > mu0)
        for h in (half, ~half):
            nh = np.maximum((M & h).sum(1), 1)
            ok &= ((M & h) * r).sum(1) / nh > r[cur & h].mean()
        if not ok.any():
            break
        b = int(np.argmax(np.where(ok, t, -9)))
        rule.append(C[b]); cur = M[b]; mu0, t0 = mu[b], t[b]
        trace.append((C[b], mu0 * 100, t0, int(n[b])))
    return rule, trace


def fit_score(d, top=.2):
    """두 번째 방식: 발견 구간에서 유의한(|t|>3) 특징들을 겹치지 않게 골라 순위를 동일가중 평균한 점수. 상위 20%만 매수."""
    t = {f: ic(d, f)[1] for f in FEATS}
    pick, R = [], d[FEATS].rank()
    for f in sorted((f for f in t if abs(t[f]) > 3), key=lambda f: -abs(t[f])):
        if all(abs(R[f].corr(R[g])) < .6 for g in pick):
            pick.append(f)
    ref = {f: np.sort(d[f].dropna().to_numpy()) for f in pick}

    def sc(x):
        return np.mean([np.sign(t[f]) * (np.searchsorted(ref[f], x[f].fillna(np.median(ref[f]))) / len(ref[f]) - .5) for f in pick], axis=0) if pick else np.zeros(len(x))
    return [(f, round(t[f], 1)) for f in pick], sc, np.quantile(sc(d), 1 - top) if pick else 9


def summ(x):
    r = x.ret60
    if not len(r):
        return dict(n=0)
    ex = (r - x.base60) * 100
    g = x.groupby(x.date.dt.to_period("M")).ret60.agg(["sum", "size"]).to_numpy()
    b = g[np.random.default_rng(0).integers(0, len(g), (2000, len(g)))].sum(1)
    lo, hi = np.percentile(b[:, 0] / b[:, 1] * 100, [2.5, 97.5])
    me = ex.groupby(x.date.dt.to_period("M")).agg(["sum", "size"]).to_numpy()
    se = np.sqrt(((me[:, 0] - ex.mean() * me[:, 1]) ** 2).sum()) / len(ex)
    return dict(n=len(r), win=(r > 0).mean() * 100, avg=r.mean() * 100, lo=lo, hi=hi, excess=ex.mean(), ex_t=ex.mean() / se if se > 0 else np.nan, med=r.median() * 100, avg20=x.ret20.mean() * 100, avg120=x.ret120.mean() * 100,
                big=(r >= .3).mean() * 100, crash=(r <= -.2).mean() * 100)


def data(file="signals.parquet"):
    """base60: 같은 달·같은 시장 돌파 종목 전체의 평균 60일 수익률"""
    d, s = load(file=file), load()
    b = s.groupby([s.market, s.date.dt.to_period("M")]).ret60.mean()
    d["base60"] = b.reindex(pd.MultiIndex.from_arrays([d.market, d.date.dt.to_period("M")])).to_numpy()
    return d


def job(a):
    m, year = a
    d = data(); d = d[d.market == m].reset_index(drop=True)
    if year is None:
        a = d[d.date < "2019"].reset_index(drop=True)
        rule, tr = search(a)
        pick, sc, th = fit_score(a)
        return m, year, rule, tr, (pick, d[sc(d) > th])
    cut = pd.Timestamp(year, 1, 1)
    train = d[d.date < cut - pd.Timedelta(days=95)].reset_index(drop=True)     # 60거래일 결과가 확정된 신호만 학습
    rule, tr = search(train)
    te = d[d.date.dt.year == year]
    pick, sc, th = fit_score(train)
    c = ["t", "j", "date", "ret20", "ret60", "ret120", "base60", "market"]
    return m, year, rule, tr, (te[mask(te, rule)][c], te[sc(te) > th][c])


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
    J = [(m, y) for m in ("KOSDAQ", "KOSPI") for y in (None, *range(2015, 2027))]
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(job, J, chunksize=1))
    D, Q = data(), data("controls.parquet")
    wf = []
    for m in ("KOSDAQ", "KOSPI"):
        d, q = D[D.market == m], Q[Q.market == m]
        rule = next(x[2] for x in R if x[0] == m and x[1] is None)
        print(f"\n######## {m} 발견 구간 규칙 탐색")
        for s in next(x[3] for x in R if x[0] == m and x[1] is None):
            print("  ", s)
        rows = {}
        for lab, a, b in (("발견 2011-18", "2011", "2018-12-31"), ("검증 2019-26", "2019", "2026-12-31")):
            x, c = d[(d.date >= a) & (d.date <= b)], q[(q.date >= a) & (q.date <= b)]
            rows[lab, "돌파 전체"] = summ(x)
            for i in range(1, len(rule) + 1):
                rows[lab, f"조건 {i}개"] = summ(x[mask(x, rule[:i])])
            pick, sel = next(x[4] for x in R if x[0] == m and x[1] is None)
            rows[lab, "점수 상위20%"] = summ(sel[(sel.date >= a) & (sel.date <= b)])
            rows[lab, "조건에서 탈락"] = summ(x[~mask(x, rule)])
            rows[lab, "비돌파+같은조건"] = summ(c[mask(c, rule)])
            rows[lab, "비돌파 전체"] = summ(c)
        print(pd.DataFrame(rows).T.round(2).to_string())
        print("점수에 쓴 특징", pick)
        print("전진분석(매년 과거만으로 규칙 재탐색)")
        for x in R:
            if x[0] == m and x[1]:
                te = d[d.date.dt.year == x[1]]
                u, v = x[4]
                wf += [u.assign(kind="규칙"), v.assign(kind="점수")]
                print("  ", x[1], f"규칙 {len(u)}건 {u.ret60.mean() * 100:.2f}% | 점수 {len(v)}건 {v.ret60.mean() * 100:.2f}% | 전체 {te.ret60.mean() * 100:.2f}% |", " & ".join(f"{f}{o}{v:g}" for f, o, v in x[2]))
        w = pd.concat(wf); w = w[w.market == m]; al = d[d.date >= "2015"]
        print(pd.DataFrame({"전진 규칙": summ(w[w.kind == "규칙"]), "전진 점수": summ(w[w.kind == "점수"]), "돌파 전체": summ(al),
                            "2019~ 전진 규칙": summ(w[(w.kind == "규칙") & (w.date >= "2019")]), "2019~ 전진 점수": summ(w[(w.kind == "점수") & (w.date >= "2019")]), "2019~ 전체": summ(al[al.date >= "2019"])}).T.round(2).to_string())
    if "--with-market" not in sys.argv:
        json.dump([dict(market=m, year=y, rule=[(f, o, float(v)) for f, o, v in r]) for m, y, r, *_ in R], open("rules.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
