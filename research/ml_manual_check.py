"""주 1회·2주 1회 운용 점검: 결정 요일(5거래일 주기의 시작점)을 바꿔도 유지되는지, 비용·거래대금 조건, 지수 대비 초과수익."""
import _root
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_manual as M

BASE = dict(ticks=1, extra=.001)


def init(hs):
    M.init(hs); S, D = A._G["S"], A._G["D"]; n = np.arange(D.T); A._G["cyc"] = lambda k, o: n % k == o


def job(a):
    name, k, off, n, s, px, kw = a; A._G["S"].O = A._G["px"][px]; D = A._G["D"]; b = D.day("2019-01-01")
    e, tr, s0 = A.run(names=n, sell=s, when=A._G["cyc"](k, off), **(BASE | dict(seeds=4) | kw)); r = dict(이름=name, 주기=k, 시작=off)
    for m, i, z in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
        q = M.met(e[:, i - s0:z - s0]); r |= {f"{m}_{c}": q[c] for c in ("CAGR", "MDD", "Sharpe")}
    v = D.val20[tr[:, 1].astype(int) - 1, tr[:, 3].astype(int)]
    return r | dict(주당주문=2 * len(tr) / e.shape[0] / (e.shape[1] / 245) / 52, 보유중앙=np.median(tr[:, 2] - tr[:, 1]), 승률=(tr[:, 4] > 0).mean() * 100, 이익평균=tr[tr[:, 4] > 0, 4].mean() * 100, 손실평균=tr[tr[:, 4] <= 0, 4].mean() * 100, 최악=tr[:, 4].min() * 100, 반토막비율=(tr[:, 4] <= -.5).mean() * 100, 반토막_연건수=(tr[:, 4] <= -.5).sum() / e.shape[0] / (e.shape[1] / 245), 거래대금중앙=np.median(v) / 1e8, curve=np.diff(np.log(e), axis=1).mean(0))


if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.unicode.east_asian_width", True); hs = [int(x) for x in sys.argv[1].split(",")]; full = len(sys.argv) > 3
    V = [("주1회 10종목 70%", 5, 10, .3, "하루평균", {}), ("2주1회 10종목 70%", 10, 10, .3, "하루평균", {})]
    if full: V += [("주1회 5종목 70%", 5, 5, .3, "하루평균", {}), ("주1회 10종목 50%", 5, 10, .5, "하루평균", {}), ("주1회 10종목 80%", 5, 10, .2, "하루평균", {}), ("주1회 15종목 70%", 5, 15, .3, "하루평균", {}), ("주1회 10종목 70% 2호가+0.1%", 5, 10, .3, "하루평균", dict(ticks=2)), ("주1회 10종목 70% 10억+", 5, 10, .3, "하루평균", dict(lo=1e9)), ("주1회 10종목 70% 5억+", 5, 10, .3, "하루평균", dict(lo=5e8)), ("주1회 10종목 70% 시가", 5, 10, .3, "시가", {}), ("4주1회 10종목 70%", 20, 10, .3, "하루평균", {})]
    todo = [(n, k, o, c, s, px, kw) for n, k, c, s, px, kw in V for o in (range(5) if k == 5 else range(0, k, k // 5))]
    with ProcessPoolExecutor(int(sys.argv[2]), initializer=init, initargs=(hs,)) as ex: r = pd.DataFrame(ex.map(job, todo))
    g = r.groupby("이름", sort=False); c = ["전_CAGR", "후_CAGR", "전_Sharpe", "후_Sharpe", "후_MDD", "전체_MDD", "주당주문", "보유중앙", "승률", "이익평균", "손실평균", "최악", "반토막비율", "반토막_연건수", "거래대금중앙"]
    o = g[c].mean(); o["후_최저요일"], o["후_최고요일"], o["전_최저요일"] = g.후_CAGR.min(), g.후_CAGR.max(), g.전_CAGR.min(); print("모델", hs); print(o.round(1).to_string())
    if full:
        o.round(3).to_csv(f"results_ml_manual_{'_'.join(map(str, hs))}.csv", encoding="utf-8-sig"); D = A.Short().D; s0 = D.day("2013-01-10"); yr = D.dates[s0 + 1:].year; ret = {m: np.diff(np.log(D.index[m].ffill().to_numpy()[s0:])) for m in ("KOSPI", "KOSDAQ")}; mon = pd.factorize(D.dates[s0 + 1:].to_period("M"))[0]
        for n in ("주1회 10종목 70%", "2주1회 10종목 70%"):
            cv = np.mean(np.stack(r[r.이름 == n].curve), 0)[:len(yr)]; print("\n", n, "연도별", {int(y): (round((np.exp(cv[yr == y].sum()) - 1) * 100), round((np.exp(ret["KOSPI"][yr == y].sum()) - 1) * 100), round((np.exp(ret["KOSDAQ"][yr == y].sum()) - 1) * 100)) for y in np.unique(yr)}, "(전략, 코스피, 코스닥)")
            for m in ret:
                x = pd.Series((cv - ret[m])[yr >= 2019]).groupby(mon[yr >= 2019]).sum().to_numpy(); q = np.random.default_rng(0); st = q.integers(0, len(x), (4000, len(x) // 3 + 1)); bs = x[(st[:, :, None] + np.arange(3)) % len(x)].reshape(4000, -1)[:, :len(x)].mean(1) * 12; print(f"   {m} 대비 2019-26 연 초과 {x.mean()*1200:.1f}%p, 90% 구간 {np.quantile(bs,.05)*100:.1f}~{np.quantile(bs,.95)*100:.1f}, 0 이하 확률 {(bs<=0).mean():.3f}")
