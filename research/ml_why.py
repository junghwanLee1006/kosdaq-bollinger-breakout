"""매일 20종목과 매주 10종목의 차이 분해: 종목 수 x 확인 주기 x 매도 기준을 하나씩 바꾸고, 보유 종목의 순위와 수익도 비교한다."""
import _root
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A
import ml_manual as M


def init():
    M.init([5, 10, 20]); S, D = A._G["S"], A._G["D"]; S.O = A._G["px"]["하루평균"]; A._G["fw"] = np.vstack([A._G["last"][1:] / A._G["last"][:-1] - 1, np.full((1, D.N if hasattr(D, "N") else S.C.shape[1]), np.nan)])


def job(a):
    f, off, n, s = a; D, R = A._G["D"], A._G["R"]; w = None if f == "매일" else A._G["when"]["주1회"] if off == "주말" else np.arange(D.T) % 5 == off
    e, tr, s0 = A.run(names=n, sell=s, when=w, ticks=1, extra=.001, seeds=12 if f == "매일" else 12 if off == "주말" else 4); b = D.day("2019-01-01"); yrs = (e.shape[1] - 1) / 245
    q, i0, i1, j = tr[:, :4].astype(int).T; d = np.concatenate([np.arange(x, y) for x, y in zip(i0, i1)]); jj = np.repeat(j, i1 - i0); age = np.concatenate([np.arange(y - x) for x, y in zip(i0, i1)])
    rk = R[d, jj]; r = A._G["fw"][d, jj]; mk = np.nanmean(np.where(np.isfinite(R), A._G["fw"], np.nan), axis=1)[d]; x = (r - mk) * 1e4; g = lambda m: np.nanmean(x[m])
    c = lambda z: (z[:, -1] / z[:, 0]) ** (245 / (z.shape[1] - 1)) - 1
    return dict(주기=f, 요일=off, 종목=n, 매도=f"하위{s*100:.0f}%", 전=c(e[:, :b - s0]).mean() * 100, 후=c(e[:, b - 1 - s0:]).mean() * 100, 전체=c(e).mean() * 100, 전체sd=c(e).std() * 100, 최종=np.exp(np.log(e[:, -1]).mean()), 보유순위=np.nanmean(rk) * 100, 상위10밖=np.nanmean(rk < .9) * 100, 연회전=len(tr) / e.shape[0] / yrs / n, 하루초과bp=np.nanmean(x), 첫5일=g(age < 5), d6_10=g((age >= 5) & (age < 10)), d11_20=g((age >= 10) & (age < 20)), d21=g(age >= 20), 변동성=np.diff(np.log(e), axis=1).std(1).mean() * 245 ** .5 * 100)


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40)
    todo = [("매일", "-", n, s) for n, s in itertools.product((20, 10), (.5, .3))] + [("매주", o, n, s) for n, s in itertools.product((20, 10), (.5, .3)) for o in ("주말", 0, 1, 2, 3, 4)]
    with ProcessPoolExecutor(6, initializer=init) as ex: r = pd.DataFrame(ex.map(job, todo))
    r["구분"] = np.where(r.주기 == "매일", "매일", np.where(r.요일.astype(str) == "주말", "매주(주말)", "매주(5개 요일 평균)")); r["로그최종"] = np.log(r.최종)
    o = r.groupby(["구분", "종목", "매도"], sort=False).mean(numeric_only=True); o["최종"] = np.exp(o.로그최종); print(o.drop(columns="로그최종").round(1).to_string()); o.round(3).to_csv("results_ml_why.csv", encoding="utf-8-sig")
    print(r[(r.주기 == "매주") & (r.종목 == 10) & (r.매도 == "하위30%")][["요일", "전", "후", "전체", "최종"]].round(1).to_string(index=False))
    init(); D, R, F = A._G["D"], A._G["R"], A._G["fw"]; s0 = D.day("2013-01-10"); x = F[s0:-1] - np.nanmean(np.where(np.isfinite(R[s0:-1]), F[s0:-1], np.nan), axis=1)[:, None]; rr = R[s0:-1]
    print("순위 구간별 다음날 초과(bp)", {f"{a:.2f}-{b:.2f}": round(float(np.nanmean(x[(rr > a) & (rr <= b)]) * 1e4), 1) for a, b in ((.99, 1), (.9, .99), (.7, .9), (.5, .7), (.3, .5), (0, .3))})
