"""주가가 높은 신호를 사지 않으면 어떤지 이웃 값과 다른 방법까지 본다(idea_fresh.py의 2번, weak_price.py).
  N만원 이하: 신호일 종가가 그 값 이하인 종목만 산다 | 순위: 그날 코스닥 거래 대상 안에서 주가가 상위 몇 %면 뺀다 | 시총: 시가총액이 얼마 이하인 종목만(주가가 시가총액을 대신한 것인지)
채택 기준은 idea_weak.py와 같고, 재는 방법(절대값과 순위)을 바꿔도 어느 기간에서든 0.5%p 넘게 나빠지지 않아야 한다. 실행: python compare.py idea_price all | python compare.py idea_price
결과(2026-12-30): 탈락. 1.5~3만원과 상위 10~20%는 +2~5/+2~3/+1~4%p로 기준에 들지만, 신호에서는 2022년 이후 효과가 없으므로 그 기간의 +3.8%p를 이 규칙의 몫으로 볼 수 없다. 최대 하락이 2~4%p 깊어지고, 1만원이나 상위 40%로 넓히면 2022-26년이 9%p 나빠진다."""
from functools import partial

import numpy as np
import pandas as pd

from idea_fresh import cheap


def place(D):
    if not hasattr(D, "pricerank"): D.pricerank = pd.DataFrame(np.where(D.universe(min_value=3e8, min_price=1000) & D.kosdaq, D.rawclose, np.nan)).rank(axis=1, pct=True).to_numpy(np.float32)
    return D.pricerank


def under(x, D, t, j, r): return ~(place(D)[t, j] > 1 - x)
def small(x, D, t, j, r): return D.mcap[t, j] <= x


IDEAS = {f"주가 {x:g}만원 이하": dict(keep=partial(cheap, x * 1e4)) for x in (1, 1.5, 2, 2.5, 3, 4)} | {f"주가 상위 {x}% 뺌": dict(keep=partial(under, x / 100)) for x in (10, 20, 30, 40)} | {f"시총 {x}억 이하": dict(keep=partial(small, x * 1e8)) for x in (1500, 3000, 5000)}
