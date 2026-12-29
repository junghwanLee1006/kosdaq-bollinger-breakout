"""물타기 비교 실험. 코스닥 확정 신호, 전체 신호와 거래대금 16.5억 미만 신호 두 가지로 본다."""
import _root
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE
import exit_search as xs
from avg_down import Book

T3 = (1 / 3,) * 3
ADD = {"안함": ((), (1.,)), "-10% 1회": ((.1,), (.5, .5)), "-15% 1회": ((.15,), (.5, .5)), "-20% 1회": ((.2,), (.5, .5)), "-10,-20% 균등": ((.1, .2), T3), "-10,-20% 두배씩": ((.1, .2), (1 / 7, 2 / 7, 4 / 7)), "-7,-14,-21% 균등": ((.07, .14, .21), (.25,) * 4)}
STOP = {"첫매수-30": ("first", .3), "평단-30": ("avg", .3), "첫매수-50": ("first", .5), "없음": ("first", None)}
# 돈 마련: 예약=종목당 1/20 예산을 떼어 둠, 여유=처음 살 금액 기준으로 40종목을 사고 추가분은 그때 남은 현금으로
MONEY = {"예약": dict(names=20, base=20, reserve=True), "여유현금": dict(names=40, base=20, reserve=False)}
_B = {}


def init():
    D = xs.Data(); s = xs.entry_signal(D)
    with np.errstate(all="ignore"):
        _B.update(전체=Book(D, s), 소형=Book(D, s & (D.val20 < 1.65e9)))


def job(a):
    u, label, tp, stop, kw = a
    B = _B[u]; D = B.D; m, sl = STOP[stop]; e, rec, ex = B.run(tp, sl, stop=m, **kw)
    s0, b = D.day("2011-01-10"), D.day("2019-01-01"); r = dict(신호=u, 물타기=label[0], 자금=label[1], 익절=tp, 손절=stop)
    for n, i, z in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
        q = xs.met(e[:, i - s0:z - s0]); r |= {f"{n}_{k}": q[k] for k in ("CAGR", "MDD", "Sharpe")}
    p, sp, bud, na, h, kind = rec[:, 5], rec[:, 6], rec[:, 7], rec[:, 4], rec[:, 3] - rec[:, 2] + 1, rec[:, 8]
    y = pd.DataFrame(e.T, index=D.dates[s0:]).resample("YE").last(); y = (y / y.shift(1).fillna(1.0) - 1).mean(axis=1) * 100
    return r | dict(투자비중=ex * 100, 승률=(p > 0).mean() * 100, 물탄비율=(na > 0).mean() * 100, 물탄거래_승률=(p[na > 0] > 0).mean() * 100 if (na > 0).any() else np.nan, 예산대비평균=(p / bud).mean() * 100, 예산대비_평균손실=(p / bud)[p <= 0].mean() * 100,
                    예산대비_하위1=np.quantile(p / bud, .01) * 100, 보유중앙=np.median(h), 일년초과=(h > 250).mean() * 100, 상폐=(kind == 3).sum() / e.shape[0], year={q.year: round(v) for q, v in y.items()})


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 40)
    todo = []
    for u, tp in itertools.product(("소형", "전체"), (.1, .2)):
        for st in STOP:
            todo.append((u, ("안함", "전액"), tp, st, {}))
        todo.append((u, ("안함", "절반만투자"), tp, "첫매수-30", dict(names=20, base=40)))
        for (n, (lv, w)), (mn, mk), st in itertools.product(ADD.items(), MONEY.items(), STOP):
            if lv and (u == "소형" or st in ("첫매수-30", "평단-30")):
                todo.append((u, (n, mn), tp, st, dict(levels=lv, weights=w, seeds=8, **mk)))
    cap = [("전체", ("상한%d일" % d, "전액"), tp, "첫매수-30", dict(days=d)) for d in (5, 10, 20, 30) for tp in (.1, .2)]
    with ProcessPoolExecutor(13, initializer=init) as ex:
        r = pd.DataFrame(ex.map(job, todo + cap))
    r.drop(columns="year").round(3).to_csv("results_avg_down.csv", index=False, encoding="utf-8-sig"); r.to_pickle(CACHE / "avg_down.pkl")
    c = ["물타기", "자금", "손절", "전_CAGR", "후_CAGR", "전체_CAGR", "전_MDD", "후_MDD", "전체_MDD", "전체_Sharpe", "투자비중", "승률", "물탄비율", "물탄거래_승률", "예산대비평균", "예산대비_평균손실", "예산대비_하위1", "보유중앙", "일년초과", "상폐"]
    for u, tp in itertools.product(("소형", "전체"), (.1, .2)):
        print(f"\n### {u} 익절 {tp:.0%}"); print(r[(r.신호 == u) & (r.익절 == tp)][c].round(1).to_string(index=False))
