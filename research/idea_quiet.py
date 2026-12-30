"""거의 움직이지 않는 종목(60일 하루 변동성이 1.5%보다 작음)을 사지 않으면 어떤지, 250일선 규칙을 넣은 뒤에 다시 본다(idea_weak의 2번).
신호 전체에서 재면(weak_points.py quiet) 이런 종목의 20거래일 초과수익은 약 0%로 나머지(2.0%)보다 낮고 재는 기간(20·60·120일)을 바꿔도 같다. 하지만 코스피에서는 이런 차이가 없고, 밴드 폭으로도 설명되지 않는다.
채택 기준은 idea_weak.py와 같다. 특히 이웃한 값(1.25~1.75%, 시장 안 순위 하위 5~20%)도 어느 기간에서든 0.5%p 넘게 나빠지지 않아야 한다.
실행: python compare.py idea_quiet all | python compare.py idea_quiet
결과(2026-12-30): 탈락. 1.25~1.6%는 2019년 이후 2~4%p 낫지만, 1.75%는 2013-18년이 2.5%p, 하위 10~20%를 빼면 1.6~4.6%p 나빠진다. 같은 뜻인데 재는 방법에 따라 뒤집히고 코스피에서도 보이지 않는다."""
from functools import partial

import numpy as np
import pandas as pd

from idea_weak import moves, vol


def place(D):
    """코스닥 거래 대상 안에서 변동성의 순위(0~1)."""
    if not hasattr(D, "volrank"): D.volrank = pd.DataFrame(np.where(D.universe(min_value=3e8, min_price=1000) & D.kosdaq, vol(D), np.nan)).rank(axis=1, pct=True).to_numpy(np.float32)
    return D.volrank


def above(x, D, t, j, r): return ~(place(D)[t, j] < x)


IDEAS = {"옛 규칙": dict(fail=False)} | {f"변동성 {x}% 이상": dict(keep=partial(moves, x / 100)) for x in (1.25, 1.4, 1.5, 1.6, 1.75)} | {f"하위 {x}% 뺌": dict(keep=partial(above, x / 100)) for x in (5, 10, 15, 20)}
