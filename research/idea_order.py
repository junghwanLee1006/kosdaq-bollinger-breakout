"""40점 이상인 신호끼리는 점수가 높다고 더 벌지 않는다(weak_power.py). 그렇다면 신호의 점수는 '살 만한가'만 가리고, 교체는 보유 종목이 약한지로만 정하면 어떤가.
  순서만 바꿈: 교체 판단(20점 차이)에는 원래 점수를 쓰는 대신, 같은 날 신호들의 점수를 서로 바꿔 붙인다. 그날의 점수 묶음은 같고 누가 받는지만 다르다
      무작위: 점수가 정말 쓸모없다면 성과가 같아야 한다 | 상승률: 20일 수익률이 높은 신호가 높은 점수를 받는다 | 거꾸로: 점수가 낮은 신호가 높은 점수를 받는다
  신호를 모두 X점으로: 교체는 보유 종목이 X-20점보다 약한지로만 정해진다. 같은 날 안에서의 순서는 점수순 또는 상승률순
채택 기준은 idea_weak.py와 같다. 실행: python compare.py idea_order all | python compare.py idea_order
결과(2026-12-30): 지금 방법을 둔다. 무작위 순서는 네 번 모두 -8~-9/-5/-7%p, 거꾸로는 -16/-7/-10%p다. 우연의 폭(1.5~2%p)을 크게 넘으므로 점수순으로 사는 것은 분명히 값을 한다. 상승률순과 '보유 종목만 보고 교체'도 모두 나쁘다."""
from functools import partial

import numpy as np

from idea_power import enough, rise


def deal(kind, seed, D, t, j, r):
    """40점 이상인 신호의 점수를 같은 날 안에서 다시 나눠 준다. t는 날짜순이다."""
    out = r.copy(); ok = np.flatnonzero(r >= .4); g = np.random.default_rng(700 + seed); key = g.random(len(ok)) if kind == "random" else rise(D, 20, "raw")[0][t[ok], j[ok]] if kind == "rise" else -r[ok]
    a = ok[np.lexsort((r[ok], t[ok]))]; b = ok[np.lexsort((key, t[ok]))]; out[b] = r[a]; return out


def flat(x, kind, D, t, j, r): return np.where(np.isnan(r), r, x + 1e-3 * (r if kind == "score" else np.clip(rise(D, 20, "raw")[0][t, j], -1, 1)))
def make(f): return dict(low=0., keep=enough, rank=f)


IDEAS = {f"순서 무작위 {s}": make(partial(deal, "random", s)) for s in range(4)} | {"순서 상승률": make(partial(deal, "rise", 0)), "순서 거꾸로": make(partial(deal, "back", 0))}
IDEAS |= {f"신호 모두 {x}점, {n}순": make(partial(flat, x / 100, k)) for x in (70, 80, 90) for n, k in (("점수", "score"), ("상승률", "rise"))}
