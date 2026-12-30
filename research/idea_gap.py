"""'다음 날 시가가 신호일 종가보다 3% 넘게 높으면 사지 않는다'는 규칙이 필요한지 본다.
  python research/idea_gap.py           규칙이 쓰인 횟수와, 걸러 낸 종목의 그 뒤 수익
  python compare.py idea_gap [all]      계좌 비교
이 규칙은 시가에 사던 때 만들었다. 지금은 종가에 사므로 시가가 뜬 것은 산 값과 바로 이어지지 않는다. 대신 볼 만한 것은 하루 동안 오른 폭(사는 순간의 등락률)이다.
기준(돌리기 전에 정함). 계좌 200개, 신호를 모두 보는 계좌와 30%를 놓치는 계좌 모두에서
  없애기: 어느 기간에서도 연 0.5%p 넘게 나빠지지 않고 최대 하락이 1%p 넘게 깊어지지 않으면 없앤다. 단순한 쪽이 낫기 때문이다.
  바꾸기: 두 기간 이상에서 연 0.5%p 넘게 낫고 나빠지는 기간이 없으며, 이웃한 값도 같은 방향이면 바꾼다.
결과(2026-12-30): '없애기' 통과. 계좌 200개에서 신호를 모두 보면 +0.0/+0.6/+0.3%p, 30%를 놓치면 +0.1/+0.4/+0.1%p이고 최대 하락은 같다. 시가 1~5%나 하루 등락률로 바꿔도 나아지지 않는다.
신호를 모두 본 계좌에서 이 규칙은 14년 동안 24건을 막았다. 막힌 종목은 40거래일 뒤 코스닥보다 평균 5.1% 못했지만 건수가 적어(오차 3.7) 우연과 가르기 어렵다."""
import sys
from functools import partial

import numpy as np


def rose(x, D, t, j): return D.aclose[t, j] > D.aclose[t - 1, j] * (1 + x)       # 사는 날의 종가가 신호일 종가보다 x 넘게 높다
def fell(x, D, t, j): return D.aclose[t, j] < D.aclose[t - 1, j] * (1 - x)


IDEAS = {"규칙 없음": dict(gap=None), "시가 +1%": dict(gap=.01), "시가 +2%": dict(gap=.02), "시가 +3%": dict(gap=.03), "시가 +5%": dict(gap=.05),
         "하루 +3%": dict(gap=partial(rose, .03)), "하루 +5%": dict(gap=partial(rose, .05)), "하루 +10%": dict(gap=partial(rose, .10)), "하루 -3%": dict(gap=partial(fell, .03))}


def events():
    import _root
    import final_strategy3 as F
    import pandas as pd
    D = F.Data(); t, j, s = F.candidates(D); k = (t >= D.day("2013-01-10")) & (t < D.T - 1) & (s >= F.LOW) & (D.rawclose[t, j] >= F.FLOOR); t, j, s = t[k], j[k], s[k]; C, O, n = D.aclose, D.aopen, t + 1
    up = lambda v, d: (np.minimum(d + v, D.T - 1)); K = D.index["KOSDAQ"].ffill().to_numpy(); x = pd.DataFrame(dict(해=D.dates[t].year, 점수=s * 100, 시가=(O[n, j] / C[t, j] - 1) * 100, 하루=(C[n, j] / C[t, j] - 1) * 100, 낮=(C[n, j] / O[n, j] - 1) * 100))
    for h in (20, 40): e = up(h, n); x[f"{h}일"] = ((C[e, j] / C[n, j]) - K[e] / K[n]) * 100
    x = x[np.isfinite(x.시가)]; b = [-100, -3, -1, 0, 1, 2, 3, 5, 10, 100]
    for lab, y in (("점수 40 이상", x), ("점수 80 이상", x[x.점수 >= 80])):
        for c in ("시가", "하루"):
            g = y.groupby(pd.cut(y[c], b)); q = g[["낮", "20일", "40일"]].mean().round(1); q.insert(0, "건", g.size()); q["20일 오차"] = (g["20일"].std() / np.sqrt(g.size())).round(1); q["40일 21년까지"] = y[y.해 < 2022].groupby(pd.cut(y[y.해 < 2022][c], b))["40일"].mean().round(1); q["40일 22년부터"] = y[y.해 >= 2022].groupby(pd.cut(y[y.해 >= 2022][c], b))["40일"].mean().round(1); print(f"\n{lab}, {c} 등락률별 (코스닥보다 더 번 %)\n{q.to_string()}")


if __name__ == "__main__": events()
