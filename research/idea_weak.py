"""weak_points.py에서 찾은 약점 네 가지를 고쳐 본다.
  1) 산 지 며칠 안 된 종목을 다시 바꾼다. 산 지 5일 안의 교체(전체의 20%)는 바꾼 뒤 40거래일 동안 새 종목이 옛 종목보다 0.7~0.8% 못했다. 비용도 못 건진 교체다. -> 며칠은 바꾸지 않는다
  2) 거의 움직이지 않는 종목을 산다. 60일 변동성이 하루 1.5%보다 작은 종목(매수의 13%)은 20거래일 초과수익이 0에 가깝다(나머지는 2.5%). -> 사지 않는다
  3) 돌파가 실패해 250일선 아래로 내려간 종목을, 모델이 떨어진 종목을 좋게 보아 계속 들고 있다. 이런 종목을 바꾸면 5.2% 나았다(다른 교체는 1.3%). -> 점수를 깎아 먼저 바꾼다
  4) 아직 상단선 위에 있는 종목을, 모델이 오른 종목을 나쁘게 보아 판다. 교체의 58%인데 40거래일 뒤 차이가 0.4%라 비용도 못 건진다. -> 점수를 더해 덜 바꾼다
  (덧) 5) 손실 중인 종목의 점수를 깎는다. 손실 종목을 바꿀 때 2.7~4.4%, 이익 0~10%인 종목을 바꿀 때 -0.1%였다.
실행: python compare.py idea_weak all | python compare.py idea_weak
채택 기준(결과를 보기 전에 정했다): 신호를 모두 보는 계좌 200개에서 두 기간 이상 1%p 넘게 낫고, 나빠진 기간이 있으면 0.5%p 이내다. 이웃한 값과 30%를 놓치는 계좌, 상위 1·3종목을 뺀 계좌도 같은 방향이어야 한다.
약점을 같은 자료에서 찾았으므로 기준에 겨우 걸치면 채택하지 않는다.
결과(2026-12-30): 3번만 채택했다. 다섯 가지 모두 2019년 이후가 1~4%p 좋아졌지만, 뜻이 없는 규칙도 그만큼 움직이므로(idea_weak_luck.py) 신호 전체와 코스피에서도 보이는 것만 남겼다(weak_points.py).
  1) 계좌 200개에서 +0.4/+0.9/+0.7%p로 기준 미달  2) 다시 재는 방법에 따라 뒤집혀 탈락(idea_quiet.py)  4), 5) 2013-18년이 0.9~5.6%p 나빠져 탈락"""
from functools import partial

import numpy as np
import pandas as pd


def vol(D):
    if not hasattr(D, "vol60"): D.vol60 = pd.DataFrame(D.aclose).ffill().pct_change(fill_method=None).rolling(60, min_periods=40).std().to_numpy(np.float32)
    return D.vol60


def young(n, D, t, j, p, h): return np.nan if t - p["t"] < n else h
def broken(x, D, t, j, p, h): return h - x * (D.aclose[t, j] < D.ma250[t, j])
def trend(x, D, t, j, p, h): return h + x * (D.aclose[t, j] > D.ma250[t, j] + 1.65 * D.sd250[t, j])
def loser(x, D, t, j, p, h): return h - x * (D.aclose[t, j] < p["px"])
def moves(x, D, t, j, r): return ~(vol(D)[t, j] < x)


OLD = dict(fail=False)                                            # 250일선 규칙을 넣기 전의 규칙과 견준다
IDEAS = {f"산 지 {n}일까지 안 바꿈": dict(**OLD, mark=partial(young, n)) for n in (3, 5, 7, 10)} | {f"변동성 {x}% 이상만": dict(**OLD, keep=partial(moves, x / 100)) for x in (1.25, 1.5, 1.75)}
IDEAS |= {f"250일선 아래 -{x}점": dict(**OLD, mark=partial(broken, x / 100)) for x in (10, 20, 30)} | {f"상단선 위 +{x}점": dict(**OLD, mark=partial(trend, x / 100)) for x in (10, 20, 30)} | {f"손실 중 -{x}점": dict(**OLD, mark=partial(loser, x / 100)) for x in (10, 20)}
