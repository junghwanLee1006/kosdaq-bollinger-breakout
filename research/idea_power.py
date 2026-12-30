"""살 순서와 바꿀 순서를 정할 때 모델 점수에 최근 상승률을 더한다(weak_power.py).
까닭: 40점 이상인 코스닥 매수 신호끼리는 점수가 높다고 더 벌지 않는다. 직전 20일에 힘 있게 오르며 돌파한 신호가 더 버는데(두 시장, 세 기간 모두), 모델은 모든 종목에서 배운 '최근에 오르면 되돌아온다'를 그대로 써서 이런 신호를 낮게 본다.
  1%에 k점: 20일 수익률 1%마다 k점을 신호와 보유 종목에 똑같이 더한다(보유 종목은 점수처럼 5일 평균). 바꾸기 쉬운 정도가 달라지지 않게 하려는 것이다
  순위 w: 20일 수익률의 그날 코스닥 안 순위(0~1)에 w를 곱해 더한다. 모델 점수도 순위라서 단위가 같다
  신호만: 신호에만 더한다. 신호의 평균 상승률 8%를 빼서 더한다
40점 규칙은 모델 점수로만 본다.
채택 기준(돌리기 전에 정했다): idea_weak.py와 같다(신호를 모두 보는 계좌 200개에서 두 기간 이상 1%p 넘게 낫고, 나빠진 기간은 0.5%p 이내, 이웃한 값과 30%를 놓치는 계좌와 상위 1·3종목을 뺀 계좌도 같은 방향). 여기에 더해 k나 w를 바꿔도 결과가 완만해야 하고, 거꾸로 하면 나빠져야 한다.
실행: python compare.py idea_power all | python compare.py idea_power
결과(2026-12-30): 탈락. 어떤 크기로 더해도 2013-18년이 최대 5%p 나빠지고 2019-26년은 거의 그대로다. 주당 매매가 1.6번에서 1.7~2.4번으로 늘고 하락도 깊어진다. 10일 수익률은 2019년 이후 +2.5/+5.7%p지만 2013-18년 -1.1%p이고 이웃 값에서 -4.2%p라 역시 탈락."""
from functools import partial

import numpy as np
import pandas as pd


def rise(D, n, kind):
    """n일 수익률(%를 0.01 단위로) 또는 그날 코스닥 거래 대상 안 순위. 뒤의 것은 보유 종목에 쓸 5일 평균."""
    k = f"rise{n}{kind}"
    if not hasattr(D, k):
        C = pd.DataFrame(D.aclose).ffill(); x = C / C.shift(n) - 1
        if kind == "rank": u = D.universe(min_value=3e8, min_price=1000) & D.kosdaq; v = np.sort(np.where(u, x, np.nan), 1); m = np.isfinite(v).sum(1); x = pd.DataFrame(np.stack([np.searchsorted(v[t, :m[t]], x.to_numpy()[t]) / max(m[t], 1) for t in range(D.T)])).where(np.isfinite(x))
        x = x.fillna(0.5 if kind == "rank" else 0.); setattr(D, k, (x.to_numpy(np.float32), x.rolling(5, min_periods=1).mean().to_numpy(np.float32)))
    return getattr(D, k)


def enough(D, t, j, r): return ~(r < .4)
def sig(k, n, kind, mid, D, t, j, r): return r + k * (rise(D, n, kind)[0][t, j] - mid)
def own(k, n, kind, D, t, j, p, h): return h + k * rise(D, n, kind)[1][t, j]
def both(k, n=20, kind="raw"): return dict(low=0., keep=enough, rank=partial(sig, k, n, kind, 0.), mark=partial(own, k, n, kind))
def only(k, n=20): return dict(low=0., keep=enough, rank=partial(sig, k, n, "raw", .08))


IDEAS = {f"1%에 {k}점": both(k) for k in (.5, 1, 2, 3)} | {f"순위 {w}": both(w, kind="rank") for w in (.25, .5, 1.)} | {f"신호만 1%에 {k}점": only(k) for k in (1, 2)} | {"10일, 1%에 1점": both(1, 10), "10일, 1%에 2점": both(2, 10), "5일, 1%에 2점": both(2, 5), "거꾸로 1%에 1점": both(-1)}
