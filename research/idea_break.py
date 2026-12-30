"""돌파가 실패해 250일선 아래로 내려간 보유 종목을 먼저 바꾸는 규칙(idea_weak의 3번)을 자세히 본다.
까닭: 전략은 250일선을 크게 뚫고 오른 종목을 산다. 그 선 아래로 되돌아가면 산 까닭이 사라진 것인데, 모델은 떨어진 종목을 좋게 보아 점수를 오히려 높게 준다. 그래서 교체 순서에서 밀려 계속 들고 있다.
근거(weak_points.py points): 신호 뒤 60일 안의 코스닥 종목에서 점수가 같아도 250일선 아래면 20거래일에 1.8%(오차 0.4) 덜 번다. 전략에 쓴 적 없는 코스피에서도 0.9%(오차 0.3) 덜 번다. 점수로 치면 50점이 넘는다.
그래서 감점 크기를 고르지 않고 '점수와 상관없이 맨 먼저'(100점)를 본안으로 삼고, 작은 감점은 이웃 값으로만 본다.
  닷새 평균: 점수처럼 최근 5거래일 가운데 선 아래에 있던 날의 비율만큼 깎는다. 하루 이틀 스쳐 내려간 종목을 봐준다
  코스피처럼 다른 선: 120일선 아래도 같은지 본다
채택 기준은 idea_weak.py와 같다. 실행: python compare.py idea_break all | python compare.py idea_break
결과(2026-12-30): 감점이 20점이든 100점이든 2019-26년 +2.9~4.1%p, 2022-26년 +2.2~3.5%p, 2013-18년 -0.1~-0.8%p로 비슷하다. 100점은 매매가 늘고 2013-18년이 기준(0.5%p)을 넘게 나빠졌다.
그래서 새 숫자를 만들지 않고 교체의 점수 차이 20점을 요구하지 않는 것으로 정했다. 확정 형태(계좌 200개): 신호를 모두 보면 -0.45/+2.4/+1.8%p, 30%를 놓치면 0.0/+1.4/+1.6%p. 2013-18년은 기준의 경계에 있다."""
from functools import partial

import numpy as np
import pandas as pd

from idea_weak import broken


def often(D):
    if not hasattr(D, "often"): D.often = pd.DataFrame((D.aclose < D.ma250).astype(np.float32)).rolling(5, min_periods=1).mean().to_numpy(np.float32)
    return D.often


def five(x, D, t, j, p, h): return h - x * often(D)[t, j]
def sma(x, n, D, t, j, p, h): return h - x * (D.aclose[t, j] < D.ma(n)[t, j])


IDEAS = {"옛 규칙": dict(fail=False)} | {f"-{x}점": dict(fail=False, mark=partial(broken, x / 100)) for x in (20, 30, 40, 50, 70, 100)} | {f"닷새 평균 -{x}점": dict(fail=False, mark=partial(five, x / 100)) for x in (50, 100)} | {"120일선 -50점": dict(fail=False, mark=partial(sma, .5, 120)), "120일선 -100점": dict(fail=False, mark=partial(sma, 1., 120))}
