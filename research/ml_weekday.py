"""매주 방식에서 확인하는 달력상 요일(월~금)만 바꿔 비교하고, 매일 20종목과의 차이가 우연 범위인지 본다."""
import _root
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_manual as M

warnings.filterwarnings("ignore")


def init():
    M.init([5, 10, 20]); A._G["S"].O = A._G["px"]["하루평균"]


def job(a):
    k, n, s = a; D = A._G["D"]; w = None
    if k is not None:                                                      # 그 주에서 요일이 k 이하인 마지막 거래일, 없으면 첫 거래일
        wk = np.asarray(D.dates.to_period("W").astype(str)); dow = D.dates.dayofweek.to_numpy(); w = np.zeros(D.T, bool)
        for g in pd.Series(np.arange(D.T)).groupby(wk).indices.values(): m = g[dow[g] <= k]; w[m[-1] if len(m) else g[0]] = True
    e, _, s0 = A.run(names=n, sell=s, when=w, ticks=1, extra=.001, seeds=12); b = D.day("2019-01-01") - s0
    c = lambda z: ((z[:, -1] / z[:, 0]) ** (245 / (z.shape[1] - 1)) - 1).mean() * 100
    return dict(요일="매일" if k is None else "월화수목금"[k], 종목=n, 매도=f"하위{s*100:.0f}%", 전=c(e[:, :b]), 후=c(e[:, b - 1:]), 전체=c(e), 최종=np.exp(np.log(e[:, -1]).mean()), curve=np.log(e).mean(0), s0=s0)


if __name__ == "__main__":
    pd.set_option("display.unicode.east_asian_width", True)
    todo = [(None, 20, .5)] + [(k, n, s) for n, s in ((10, .3), (10, .5), (20, .3), (20, .5)) for k in range(5)]
    with ProcessPoolExecutor(6, initializer=init) as ex: r = pd.DataFrame(ex.map(job, todo))
    r.drop(columns=["curve", "s0"]).round(3).to_csv("results_ml_weekday.csv", index=False, encoding="utf-8-sig"); r["방식"] = r.종목.astype(str) + "/" + r.매도
    for c in ("전", "후", "전체", "최종"): print(c); print(r[r.요일 != "매일"].pivot(index="방식", columns="요일", values=c)[list("월화수목금")].round(1).to_string())
    print("매일 20", r.iloc[0][["전", "후", "전체", "최종"]].round(1).to_dict())
    D = A.Short().D; dt = D.dates[r.s0[0] + 1:]; mon = pd.factorize(dt.to_period("M"))[0]; q = np.random.default_rng(0); base = np.diff(r.curve[0]); t = r[(r.종목 == 10) & (r.매도 == "하위30%")]; cv = {k: np.diff(v) for k, v in zip(t.요일, t.curve)}; cv["5요일 평균"] = np.mean(list(cv.values()), 0)
    def boot(d):
        x = pd.Series(d).groupby(mon).sum().to_numpy(); st = q.integers(0, len(x), (5000, len(x) // 3 + 1)); z = x[(st[:, :, None] + np.arange(3)) % len(x)].reshape(5000, -1)[:, :len(x)].mean(1) * 1200; return f"{x.mean()*1200:.1f}%p/년, 90% 구간 {np.quantile(z,.05):.1f}~{np.quantile(z,.95):.1f}, 0 이하 확률 {(z<=0).mean():.3f}"
    for k, v in cv.items(): print("매일20 - 매주10(", k, ")", boot(base - v))
    print("화수목 평균 - 금", boot(np.mean([cv[k] for k in "화수목"], 0) - cv["금"]))
    z = pd.Series(base - cv["금"], index=dt).groupby(dt.year).sum(); print("연도별 로그 차이(매일20 - 금요일10)", z.round(3).to_dict(), round(z.sum(), 3))
