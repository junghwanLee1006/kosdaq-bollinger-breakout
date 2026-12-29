"""물타기 없이 종목 수만 늘린 비교군(30, 40종목)과, 손실 종목에 더 사는 대신 다른 신호를 사는 경우의 비교."""
import _root
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from build_cache import CACHE
import avg_down_test as T

if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.unicode.east_asian_width", True)
    todo = [("소형", ("안함", f"{n}종목"), tp, st, dict(names=n, base=n)) for n in (30, 40) for tp in (.1, .2) for st in T.STOP]
    with ProcessPoolExecutor(8, initializer=T.init) as ex:
        r = pd.DataFrame(ex.map(T.job, todo))
    r.drop(columns="year").round(3).to_csv("results_avg_down_control.csv", index=False, encoding="utf-8-sig")
    a = pd.concat([r, pd.read_pickle(CACHE / "avg_down.pkl")]); a = a[(a.신호 == "소형") & a.자금.isin(["전액", "30종목", "40종목", "여유현금"]) & a.손절.isin(["첫매수-30", "없음"])]
    print(a.sort_values(["익절", "손절", "자금"])[["익절", "손절", "물타기", "자금", "전_CAGR", "후_CAGR", "전체_CAGR", "전체_MDD", "전체_Sharpe", "투자비중", "승률"]].round(2).to_string(index=False))
