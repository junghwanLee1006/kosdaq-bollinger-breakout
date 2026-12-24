"""기술설명서(ml_tech_doc.html)에 들어갈 숫자를 계산해 cache/에 저장한다. 인자: account | score | importance, 작업 수.
account: 매주 10·20종목 계좌(2013년 1,000만원 시작)의 추이와 거래 통계, score: 조건별 종목 수와 점수의 예측력, importance: 지표를 섞었을 때 예측력이 줄어드는 정도."""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import ml_account as A
import ml_final as F
import ml_gap as G
from build_cache import ML as CACHE
from engine import COMMISSION
from short_ml import MIN_PRICE, MIN_VALUE

warnings.filterwarnings("ignore")
RULES = ("매주 10종목, 하위 50%", "매주 20종목, 하위 50%")
# 지표 묶음: 서로 비슷한 지표끼리는 하나를 섞어도 다른 지표가 대신하므로 묶음 단위로도 잰다
GROUPS = {"기간별 수익률": ["r1", "r2", "r3", "r5", "r10", "r20", "r60", "r120", "r249"], "밤사이·장중 움직임": ["on1", "day1", "on5", "day5", "on20", "day20"], "가격 위치": ["pos1", "pos5", "hi20", "hi250", "z250", "z20", "rz1", "rz5"],
          "변동성": ["sd20", "sd60", "sdr", "max20", "min20", "hl20"], "거래량·유동성": ["vr1", "vr5", "turn", "val", "illiq", "upv"], "규모·가격대·시장": ["mcap", "price", "kosdaq"],
          "재무": ["op_mcap", "ni_mcap", "eq_mcap", "op_as", "dop_mcap", "eq_as"]}
HS = (5, 10, 20)
IMP = [(y, h) for h in (5, 20) for y in (2014, 2017, 2020, 2023, 2026)]                      # 중요도를 재는 연도와 예측 기간. 평가는 5거래일에 하루씩만 한다


def account(a):
    rule, k = a; n, s, _ = F.RULE[rule]; S, D, R = A._G["S"], A._G["D"], A._G["R"]; e, tr, s0 = A.run(names=n, sell=s, when=A._G["wd"][k], ticks=1, extra=.001, seeds=6)
    i0, i1, j = tr[:, 1:4].astype(int).T; ret, c = tr[:, 4], tr[:, 5]; r = R[i1 - 1, j]; gone = ~np.isfinite(D.aclose[i1, j]); out = ~np.isfinite(r) & ~gone; d = i1 - 1
    cost = A._G["tick"][i0, j] + A._G["tick"][i1, j] + .002 + 2 * COMMISSION + D.tax[i1]; lowv, lowp = D.val20[d, j] < MIN_VALUE, D.rawclose[d, j] < MIN_PRICE; w = pd.Series(D.dates.year.to_numpy()[i1]); y = pd.DataFrame(e.T, index=D.dates[s0:])
    st = dict(보유중앙=np.median(i1 - i0), 보유평균=(i1 - i0).mean(), 승률=(ret > 0).mean() * 100, 거래평균=ret.mean() * 100, 거래중앙=np.median(ret) * 100, 이익평균=ret[ret > 0].mean() * 100, 손실평균=ret[ret <= 0].mean() * 100, 손실50=(ret <= -.5).mean() * 100, 상위1제외=ret[ret < np.quantile(ret, .99)].mean() * 100, 상위5제외=ret[ret < np.quantile(ret, .95)].mean() * 100, 왕복비용=np.nanmean(cost) * 100, 왕복비용2022후=np.nanmean(cost[i1 >= D.day("2022-01-01")]) * 100, 시총중앙=np.nanmedian(D.mcap[i0 - 1, j]) / 1e8, 거래대금중앙=np.nanmedian(D.val20[i0 - 1, j]) / 1e8, 코스닥=D.kosdaq[i0 - 1, j].mean() * 100, 종가중앙=np.nanmedian(D.rawclose[i0 - 1, j]),
              매도_순위=(np.isfinite(r) & ~gone).mean() * 100, 매도_거래대금=(out & lowv).mean() * 100, 매도_가격=(out & ~lowv & lowp).mean() * 100, 매도_기타=(out & ~lowv & ~lowp).mean() * 100, 매도_상폐=gone.mean() * 100,
              매수액중앙=np.median(c) * A.MONEY / 1e4, 매수액10=np.quantile(c, .1) * A.MONEY / 1e4, 매수액90=np.quantile(c, .9) * A.MONEY / 1e4, 거래수=len(tr) / len(e))
    inv, z = e - A._G["cash"], D.day("2022-01-01") - 1 - s0; up = (1 - R[i0 - 1, j]) * 100; st |= dict(매수순위중앙=np.median(up), 매수순위90=np.quantile(up, .9), 투입금2021전=F.twr(e[:, :z + 1], inv[:, :z + 1]), 투입금2022후=F.twr(e[:, z:], inv[:, z:]))
    f = F.job(("", rule, k, None, {})); bad = sorted({(round(float(ret[x]) * 100, 1), str(D.names[j[x]]), str(D.dates[i0[x]].date()), str(D.dates[i1[x]].date())) for x in np.argsort(ret)[:12]})
    return rule, k, e, 1 - A._G["cash"] / e, st | {x: f[x] for x in ("전", "후", "전체", "누적2022후", "MDD", "주당주문", "투입금수익", "투입금수익후", "주식비중", "주식비중2022후", "한도걸림", "매수5초과")}, s0, bad


def do_account(workers):
    with ProcessPoolExecutor(workers, initializer=G.init) as ex: Z = list(ex.map(account, [(r, k) for r in RULES for k in range(5)]))
    D = A.Short().D; s0 = Z[0][5]; dt = D.dates[s0:]; o = {}; res = {}
    for m in ("KOSPI", "KOSDAQ"): x = D.index[m].ffill().to_numpy()[s0:]; o[m] = x / x[0]
    for r in RULES:
        E = np.vstack([z[2] for z in Z if z[0] == r]); o[r] = np.exp(np.log(E).mean(0)); o[r + "|lo"], o[r + "|hi"] = E.min(0), E.max(0); o[r + "|주식"] = np.vstack([z[3] for z in Z if z[0] == r]).mean(0) * 100
        q = {k: float(np.mean([z[4][k] for z in Z if z[0] == r])) for k in Z[0][4]}; q |= dict(계좌수=len(E), 최저=float(E[:, -1].min()), 최고=float(E[:, -1].max()), 전체최저=float(F.cagr(E[np.argmin(E[:, -1])][None])), 전체최고=float(F.cagr(E[np.argmax(E[:, -1])][None])))
        g = np.diff(np.log(o[r]))
        for y in ("2013", "2019", "2022"):
            w = dt[1:] >= y; mon = pd.factorize(dt[1:][w].to_period("M"))[0]
            for m in ("KOSPI", "KOSDAQ"): q[f"{m} 대비 {y}"] = F.boot((g - np.diff(np.log(o[m])))[w], mon)
        q["최악"] = sorted({b for z in Z if z[0] == r for b in z[6]})[:6]; res[r] = q
    for m in ("KOSPI", "KOSDAQ"):
        x = o[m]; b, z = D.day("2019-01-01") - 1 - s0, D.day("2022-01-01") - 1 - s0; res[m] = dict(전=F.cagr(x[None, :b + 1]), 후=F.cagr(x[None, b:]), 전체=F.cagr(x[None]), 누적2022후=(x[-1] / x[z] - 1) * 100, MDD=(x / np.maximum.accumulate(x) - 1).min() * 100, 최종=x[-1])
    pd.DataFrame(o, index=dt).to_parquet(CACHE / "ml_doc_curve.parquet"); json.dump(res, open(CACHE / "ml_doc_account.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float); print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


def do_score(_):
    A.load(list(HS)); S, D, R = A._G["S"], A._G["D"], A._G["R"]; T = D.T - 1; res = {}
    L = np.isfinite(D.rawclose); com = np.array([x.endswith("0") for x in D.tickers]); sp = pd.Series(D.names.astype(str)).str.contains("스팩").to_numpy(); halt = (L & ~(D.value > 0))[T - 19:T + 1].any(0); c = L[T].copy(); res["조건"] = [["상장 종목 전체(우선주 포함)", int(c.sum())]]
    for n, m in (("보통주만", com), ("스팩 제외", ~sp), ("상장 후 250거래일 이상", np.isfinite(D.sd250[T])), ("최근 20일 안에 거래정지 없음", ~halt), (f"종가 {MIN_PRICE:,}원 이상", D.rawclose[T] >= MIN_PRICE), (f"20일 평균 거래대금 {MIN_VALUE / 1e8:g}억원 이상", D.val20[T] >= MIN_VALUE)): c &= m; res["조건"].append([n, int(c.sum())])
    U = np.isfinite(R); assert c.sum() == U[T].sum(), (c.sum(), U[T].sum()); s0 = D.day("2013-01-10"); yr = D.dates[s0:].year.to_numpy(); res["연평균"] = {int(y): [round(float(U[s0:][yr == y].sum(1).mean())), round(float((U & ~D.kosdaq)[s0:][yr == y].sum(1).mean()))] for y in np.unique(yr)}
    res["마지막날"] = [str(D.dates[T].date()), int(U[T].sum()), int((U[T] & ~D.kosdaq[T]).sum()), int((U[T] & D.kosdaq[T]).sum())]
    ru = np.nanmean(np.where(U[s0:-1], D.aclose[s0 + 1:] / D.aclose[s0:-1] - 1, np.nan), axis=1); z = D.day("2022-01-01") - 1 - s0; res["대상평균"] = [float((np.exp(np.log1p(x).mean() * 245) - 1) * 100) for x in (ru[:z], ru[z:])]               # 대상 종목을 매일 같은 금액씩 들고 있을 때의 연 수익률
    res["대상평균연도"] = {int(y): float((np.prod(1 + ru[yr[1:] == y]) - 1) * 100) for y in np.unique(yr)}
    ever = U[s0:].any(0); res["상폐포함"] = [int(ever.sum()), int((ever & ~L[T]).sum())]
    v = D.val20[T, U[T] & (R[T] > .9)] * A.CAP / 1e4; res["후보한도"] = [int(len(v)), *[float(x) for x in np.quantile(v, [.1, .5, .9])], float((v >= 100).mean() * 100), float((v >= 50).mean() * 100)]
    t, j = np.load(CACHE / "ml_tj.npy").T; res["예측력"] = {}; res["십분위"] = {}
    for h in HS:
        y = np.load(CACHE / f"ml_ret_{h}.npy"); s = R[t, j]; k = np.isfinite(y) & np.isfinite(s); q = pd.DataFrame(dict(t=t[k], s=s[k], y=y[k])); g = q.groupby("t"); q["x"] = q.y - g.y.transform("mean"); q["ry"] = g.y.rank(pct=True); q["d"] = np.minimum((q.s * 10).astype(int), 9)          # 같은 날 유니버스 평균을 뺀 수익률
        z = pd.DataFrame(dict(a=q.s - g.s.transform("mean"), b=q.ry - q.groupby("t").ry.transform("mean"), t=q.t)); ic = (z.a * z.b).groupby(z.t).sum() / np.sqrt((z.a ** 2).groupby(z.t).sum() * (z.b ** 2).groupby(z.t).sum())
        dec = q.groupby(["t", "d"]).x.mean().unstack() * 100; top1 = q[q.s > .99].groupby("t").x.mean() * 100; year = D.dates[ic.index].year; mo = D.dates[ic.index].to_period("M"); im = ic.groupby(mo).mean(); res["십분위"][h] = [float(x) for x in dec.mean()]
        res["예측력"][h] = dict(전체=float(ic.mean()), t=float(im.mean() / im.std() * len(im) ** .5), 양수월=float((im > 0).mean() * 100), 상위1=float(top1.mean()), 연도={int(a): [float(ic[year == a].mean()), float(dec[9][year == a].mean()), float(dec[0][year == a].mean()), float(top1[D.dates[top1.index].year == a].mean())] for a in np.unique(year)})
        v = pd.DataFrame(dict(ic=im, 상위10=dec[9].groupby(mo).mean(), 상위1=top1.groupby(D.dates[top1.index].to_period("M")).mean(), 하위10=dec[0].groupby(mo).mean())); a, b = v[v.index.year < 2022], v[v.index.year >= 2022]
        res["예측력"][h]["변화"] = {c: [float(a[c].mean()), float(b[c].mean()), float((b[c].mean() - a[c].mean()) / (a[c].var() / len(a) + b[c].var() / len(b)) ** .5)] for c in v}
    X = np.load(CACHE / "ml_X.npy", mmap_mode="r"); names = pd.read_csv(CACHE / "ml_names.csv").iloc[:, 0].tolist(); s = R[t, j]; hi, lo = np.flatnonzero(s > .9), np.flatnonzero(s < .1); res["성향"] = {n: [float(np.nanmedian(X[:, c][hi]) * 100), float(np.nanmedian(X[:, c][lo]) * 100)] if n != "kosdaq" else [float(np.mean(X[:, c][hi]) * 100), float(np.mean(X[:, c][lo]) * 100)] for c, n in enumerate(names)}
    json.dump(res, open(CACHE / "ml_doc_score.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print({h: v["변화"] for h, v in res["예측력"].items()}); print({k: [round(x) for x in v] for k, v in res["성향"].items()})


def importance(a):
    """그 해 초까지의 자료로 학습한 모델에 그 해 자료를 넣고, 지표 하나(또는 묶음)를 같은 해 안에서 무작위로 섞었을 때 순위 상관이 몇 % 줄어드는지 잰다."""
    y, h = a; X, tj, yb, ret, end = (np.load(CACHE / f"ml_{n}.npy", mmap_mode="r") for n in ("X", "tj", "ybeg", f"ret_{h}", f"end_{h}")); t = np.asarray(tj[:, 0]); cut = yb[y - 2011]; a0, a1, b0, b1 = np.searchsorted(t, [yb[0], cut - h - 2, cut, yb[y - 2010]])
    r = np.where(np.asarray(end[a0:a1]) < cut, np.asarray(ret[a0:a1]), np.nan); z = pd.Series(r).groupby(t[a0:a1]).rank(pct=True).to_numpy(np.float32); g = np.random.default_rng(y + 1000); k = np.flatnonzero(np.isfinite(z)); k = np.sort(g.choice(k, min(len(k), 300_000), replace=False))
    M = HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=1000, l2_regularization=10., random_state=0).fit(np.asarray(X[a0 + k]), z[k] - .5); same = float(np.abs(M.predict(np.asarray(X[b0:b0 + 2000])).astype(np.float32) - np.load(CACHE / f"ml_score_{h}001.npy", mmap_mode="r")[b0:b0 + 2000]).max())
    q = np.isfinite(ret[b0:b1]) & (t[b0:b1] % 5 == 0); B, d = np.asarray(X[b0:b1])[q], t[b0:b1][q]; ry = pd.Series(np.asarray(ret[b0:b1])[q]).groupby(d).rank(pct=True).to_numpy(); u = np.unique(d, return_inverse=True)[1]; cen = lambda v: v - (np.bincount(u, v) / np.bincount(u))[u]; yc = cen(ry); sy = np.bincount(u, yc ** 2)
    def ic(P): p = cen(pd.Series(P).groupby(d).rank(pct=True).to_numpy()); return (np.bincount(u, p * yc) / np.sqrt(np.bincount(u, p ** 2) * sy)).mean()
    names = pd.read_csv(CACHE / "ml_names.csv").iloc[:, 0].tolist(); base = ic(M.predict(B)); o = {}
    for n, cols in [(n, [n]) for n in names] + list(GROUPS.items()):
        ix = [names.index(c) for c in cols]; s = B[:, ix].copy(); B[:, ix] = s[g.permutation(len(B))]; o[n] = (1 - ic(M.predict(B)) / base) * 100; B[:, ix] = s
    return dict(y=y, h=h, base=base, same=same, **o)


def do_importance(workers):
    assert sorted(sum(GROUPS.values(), [])) == sorted(pd.read_csv(CACHE / "ml_names.csv").iloc[:, 0])
    r = []
    with ProcessPoolExecutor(workers) as ex:
        for x in ex.map(importance, IMP): r.append(x); print(x["h"], x["y"], f"순위 상관 {x['base']:.3f}", flush=True)
    r = pd.DataFrame(r)
    print("저장된 1번 모델과의 예측 차이(0이면 같은 모델)", r.same.max()); m = r.drop(columns=["y", "h", "same"]).mean(); print(m.sort_values(ascending=False).round(2).to_string()); print(r.groupby("h")[list(GROUPS)].mean().round(1).to_string()); print(r.groupby("y")[list(GROUPS)].mean().round(1).to_string()); m.to_json(CACHE / "ml_doc_importance.json", force_ascii=False)


if __name__ == "__main__":
    dict(account=do_account, score=do_score, importance=do_importance)[sys.argv[1]](int(sys.argv[2]))
