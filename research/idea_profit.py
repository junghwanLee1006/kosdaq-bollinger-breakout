"""바꿔 살 신호가 끊긴 동안 이익이 난 종목을 파는 규칙(weak_profit.py에서 이어짐). 판 돈은 다음 신호가 나올 때까지 현금으로 둔다.
본안(돌리기 전에 정했다): 살 수 있는 새 신호가 5거래일 내내 없고 이익이 20% 이상이면 다음 날 종가에 판다. 나머지는 이웃 값과 다른 모양이다.
  고점에서 내려올 때: 신호가 5일 없고, 이익이 난 채로 산 뒤 고점에서 10% 내려오면 판다
  점수가 낮을 때: 신호가 5일 없고, 이익이 났고, 5일 평균 점수가 50점보다 낮으면 판다
  못 바꾼 채: 신호가 나왔더라도 이 종목보다 20점 넘게 높은 것이 5거래일 내내 없고 이익이 20% 이상이면(또는 고점에서 10% 내려오면) 판다. 사용자가 말한 상황에 가장 가깝다
  늘 익절: 신호와 상관없이 20%, 50% 오르면 판다(비교용)
실행: python compare.py idea_profit all | python compare.py idea_profit   채택 기준은 weak_profit.py에 있다.
결과(2026-12-30, 계좌 60개, 2013-18/2019-26/2022-26): 모두 탈락. 괄호는 신호를 모두 볼 때다.
  지금                        19.0/22.3/18.9 (21.1/25.5/21.9)
  본안(5일 없고 이익 20%)     19.0/22.4/19.2 (21.1/25.2/21.6)  차이가 없다. 걸리는 날이 너무 드물다
  5일 못 바꾸고 이익 20%      17.4/18.6/13.7 (18.9/21.2/16.7)  고점에서 -10%도 16.7/20.2/14.7 (18.3/23.8/19.2)
  늘 20% 익절                 17.7/16.2/9.7 (19.6/18.4/12.3), 늘 50% 익절 19.5/18.0/10.7 (21.4/20.7/14.4)
  크게 오르는 몇 종목이 성과를 만드는데 익절이 그것을 자른다."""
from functools import partial

import numpy as np

import compare as K
import final_strategy3 as F
from build_cache import CACHE
from weak_profit import dry


def held(D):
    """보유 종목의 점수(5일 평균)."""
    if not hasattr(D, "held"): D.held = np.load(next(CACHE.glob("compare_base*_5.npy")), mmap_mode="r")
    return D.held


def quiet(n, x, D, t, j, p): return dry(D)[t] >= n and D.aclose[t, j] >= p["px"] * (1 + x)
def slip(n, x, D, t, j, p): p["peak"] = max(p.get("peak", 0), D.aclose[t, j]); return dry(D)[t] >= n and p["px"] < D.aclose[t, j] <= p["peak"] * (1 - x)
def weak(n, s, D, t, j, p): return dry(D)[t] >= n and D.aclose[t, j] > p["px"] and held(D)[t, j] < s


def stuck(n, D, t, j):
    """이 종목을 바꿀 만한 신호(5일 평균 점수보다 20점 넘게 높은 것)가 n거래일 내내 없었는지."""
    if not hasattr(D, "best"): a, b, c = F.candidates(D); q = D.rawclose[a, b] >= F.FLOOR; D.best = np.zeros(D.T); np.maximum.at(D.best, a[q], c[q])
    return D.best[t - n + 1:t + 1].max() <= held(D)[t, j] + F.SWAP


def stuck_take(n, x, D, t, j, p): return D.aclose[t, j] >= p["px"] * (1 + x) and stuck(n, D, t, j)
def stuck_slip(n, x, D, t, j, p): p["peak"] = max(p.get("peak", 0), D.aclose[t, j]); return p["px"] < D.aclose[t, j] <= p["peak"] * (1 - x) and stuck(n, D, t, j)


IDEAS = {"신호 5일 없고 이익 20%면 팔기": dict(leave=partial(quiet, 5, .2)), "신호 5일 없고 이익 10%": dict(leave=partial(quiet, 5, .1)), "신호 5일 없고 이익 40%": dict(leave=partial(quiet, 5, .4)), "신호 3일 없고 이익 20%": dict(leave=partial(quiet, 3, .2)), "신호 10일 없고 이익 20%": dict(leave=partial(quiet, 10, .2)),
         "신호 5일 없고 고점에서 -10%": dict(leave=partial(slip, 5, .1)), "신호 5일 없고 50점 미만": dict(leave=partial(weak, 5, .5)), "5일 못 바꾸고 이익 20%": dict(leave=partial(stuck_take, 5, .2)), "5일 못 바꾸고 고점에서 -10%": dict(leave=partial(stuck_slip, 5, .1)), "늘 20% 익절": dict(leave=partial(K.take, .2)), "늘 50% 익절": dict(leave=partial(K.take, .5))}
