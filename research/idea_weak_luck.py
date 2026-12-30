"""idea_weak의 개선이 우연인지 가늠한다. 뜻이 없는 규칙을 같은 크기로 넣었을 때 성과가 얼마나 달라지는지 본다. 진짜 규칙은 이 폭을 뚜렷이 넘어야 한다.
  무작위로 뺌: 종목의 13%를 무작위로 골라 사지 않는다('변동성 1.5% 이상만'이 빼는 몫과 같다)
  무작위로 깎음: 종목과 분기마다 무작위로 11%를 골라 20점을 깎는다('250일선 아래 -20점'이 깎는 몫과 같다)
  거꾸로: 250일선 아래 종목에 20점을 더한다. 까닭이 맞다면 나빠져야 한다
실행: python compare.py idea_weak_luck all
결과(2026-12-30): 무작위로 뺀 10개의 차이는 2019-26년 -3.0~+2.5%p(표준편차 1.6), 2022-26년 -3.6~+3.1%p(2.2)이고 3개가 '볼 만함' 판정을 받았다. 무작위로 깎은 10개도 -1.7~+3.2%p(1.5)다. 거꾸로 하면 -1.0/-0.8/-1.3%p로 나빠졌다."""
from functools import partial

import numpy as np

from idea_weak import broken


def dice(D, s, share): return np.random.default_rng(900 + s).random((D.T // 60 + 1, D.N)) < share
def lost(s, D, t, j, r): return ~(np.random.default_rng(900 + s).random(D.N) < .13)[j]


def cut(s, D, t, j, p, h):
    k = f"dice{s}"
    if not hasattr(D, k): setattr(D, k, dice(D, s, .11))
    return h - .2 * getattr(D, k)[t // 60, j]


IDEAS = {f"무작위로 뺌 {s}": dict(fail=False, keep=partial(lost, s)) for s in range(10)} | {f"무작위로 깎음 {s}": dict(fail=False, mark=partial(cut, s)) for s in range(10)} | {"거꾸로 +20점": dict(fail=False, mark=partial(broken, -.2))}
