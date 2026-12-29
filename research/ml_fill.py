"""체결 가정 점검: 다음 날 시가 대신 그날의 평균 가격(시·고·저·종 평균) 또는 종가로 사고판다. 호가 1단위 + 0.1% 비용."""
import _root
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import ml_account as A


def init():
    A.load([5, 10]); S = A._G["S"]; A._G["px"] = {"시가": S.O, "하루평균": (S.O + S.H + S.L + S.C) / 4, "종가": np.where(S.trade, S.C, np.nan)}


def job(a):
    p, lo, hold = a; A._G["S"].O = A._G["px"][p]
    return A.job((f"{p} {'10억+' if lo else '전체'} 이탈상위{100-hold*100:.0f}%", dict(sell=hold, seeds=4, ticks=1, extra=.001, lo=lo)))


if __name__ == "__main__":
    pd.set_option("display.width", 200); pd.set_option("display.unicode.east_asian_width", True)
    with ProcessPoolExecutor(8, initializer=init) as ex: r = pd.DataFrame(ex.map(job, [(p, lo, h) for p in ("시가", "하루평균", "종가") for lo in (0, 1e9) for h in (.5, .3)]))
    c = ["규칙", "전_CAGR", "전_MDD", "후_CAGR", "후_MDD", "전체_CAGR", "보유중앙", "연거래", "승률", "전_거래당", "후_거래당"]; r[c].round(3).to_csv("results_ml_fill.csv", index=False, encoding="utf-8-sig"); print(r[c].round(1).to_string(index=False))
