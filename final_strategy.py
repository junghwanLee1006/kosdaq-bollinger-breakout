"""확정 전략 1차 버전 (2026-12-22, 코스닥 전용)

2026-12-29에 2차(final_strategy2.py), 이어서 3차 버전(final_strategy3.py)으로 바뀌었다. 신호 조건은 2차와 3차도 이 파일의 signal()을 그대로 쓴다.

매수: 아래를 종가에 모두 충족하면 다음 날 시가
  1) 종가가 250일 이동평균 + 1.65σ 를 상향 돌파 (전일 종가는 상단 이하)
  2) 종가가 250일선보다 27% 넘게 높지 않음
  3) 20일 평균 거래대금 / 시가총액 < 4.3%
  대상: 보통주, 스팩 제외, 최근 20일 거래정지 없음, 20일 평균 거래대금 3억 원 이상, 주가 500원 이상
매도: 매수일 포함 40거래일 보유 후 다음 날 시가
비중: 20종목 동일비중(5%)
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import RESULTS
from engine import Data, Exit, all_trades, portfolio, stats, trade_stats

K, MAX_GAP, MAX_TURNOVER, HOLD, SLOTS = 1.65, .27, .043, 40, 20
MIN_VALUE, MIN_PRICE, SLIP = 3e8, 500, .002
PERIODS = {"2011-18": ("2011-01-10", "2018-12-31"), "2019-26": ("2019-01-02", "2026-12-07"), "전체": ("2011-01-10", "2026-12-07")}
_D = None


def init():
    global _D
    _D = Data()


def signal(D, gap=MAX_GAP, turnover=MAX_TURNOVER):
    s = D.signals(k=K, min_value=MIN_VALUE, min_price=MIN_PRICE) & D.kosdaq
    with np.errstate(all="ignore"):
        return s & (D.aclose / D.ma250 - 1 < gap) & (D.val20 / D.mcap < turnover)


def job(a):
    label, per, gap, turnover, hold, slots, slip, seeds, skip = a
    s, ex, P = signal(_D, gap, turnover), Exit(days=hold), PERIODS[per]
    r = all_trades(_D, s, ex, *P, slip=slip)
    E = [portfolio(_D, s, ex, *P, slots=slots, rank="random", seed=k, skip=skip, slip=slip)[0] for k in range(seeds)]
    p, t = pd.DataFrame([stats(e) for e in E]), trade_stats(r.ret, r.days)
    y = pd.concat([e.resample("YE").last().pipe(lambda v: v / v.shift(1).fillna(1.0) - 1) for e in E], axis=1) * 100
    return dict(설정=label, 기간=per, 거래=t["n"], 승률=t["win"], 평균=t["avg"], 중앙값=t["med"], 손익비=t["PF"], 급락20=(r.ret <= -.2).mean() * 100, 연수익=p.CAGR.mean(), 하위10=p.CAGR.quantile(.1), 상위10=p.CAGR.quantile(.9),
                낙폭=p.MDD.mean(), 최악낙폭=p.MDD.min(), 샤프=p.Sharpe.mean(), yearly={i.year: v for i, v in y.mean(axis=1).items()})


def trade_list(D):
    s = signal(D)
    r = all_trades(D, s, Exit(days=HOLD), *PERIODS["전체"], slip=SLIP)
    t, j = r.t_in - 1, r.j
    d = lambda x: D.dates[x].strftime("%Y-%m-%d")
    return pd.DataFrame({"종목코드": D.tickers[j], "종목명": D.names[j], "신호일": d(t), "매수일": d(r.t_in), "매도일": np.where(r.closed.astype(bool), d(r.t_out), "보유중"),
                         "매수시가": D.rawopen[r.t_in, j], "수익률%": (r.ret * 100).round(2), "250일선이격%": ((D.aclose[t, j] / D.ma250[t, j] - 1) * 100).round(1),
                         "회전율%": (D.val20[t, j] / D.mcap[t, j] * 100).round(2)}).sort_values(["신호일", "종목코드"])


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
    b = dict(gap=MAX_GAP, turnover=MAX_TURNOVER, hold=HOLD, slots=SLOTS, slip=SLIP)
    J = [("확정", p, *b.values(), 40, .3) for p in PERIODS]
    V = [("이격", "gap", (.22, .25, .30, .35)), ("회전율", "turnover", (.03, .035, .05, .06)), ("보유일", "hold", (20, 30, 50, 60)), ("종목수", "slots", (10, 30)), ("슬리피지", "slip", (.005,))]
    J += [(f"{n} {v:g}", p, *(b | {k: v}).values(), 16, .3) for n, k, vs in V for v in vs for p in ("2011-18", "2019-26")]
    with ProcessPoolExecutor(12, initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, J, chunksize=1))
    print(r[r.설정 == "확정"].drop(columns="yearly").round(2).to_string(index=False))
    print(r[r.설정 != "확정"].pivot_table(index="설정", columns="기간", values=["거래", "평균", "연수익", "낙폭", "샤프"], sort=False).round(2).to_string())
    D = Data()
    x = D.index["KOSDAQ"].resample("YE").last()
    iy = (x / x.shift(1) - 1) * 100
    iy.index = iy.index.year
    print(pd.DataFrame({"전략": r[(r.설정 == "확정") & (r.기간 == "전체")].yearly.iloc[0], "코스닥": iy}).loc[2011:].T.round(1).to_string())
    print("코스닥 지수", {p: {k: round(float(v), 1) for k, v in stats(x_).items()} for p, P in PERIODS.items() for x_ in [D.index["KOSDAQ"].loc[P[0]:P[1]]]})
    r.drop(columns="yearly").to_csv(RESULTS / "results_final.csv", index=False, encoding="utf-8-sig")
    t = trade_list(D)
    t.to_csv(RESULTS / "final_trades.csv", index=False, encoding="utf-8-sig")
    print("거래 목록", len(t), "건, 보유중", (t.매도일 == "보유중").sum())
