"""compare.py에 넣는 아이디어 파일의 예. 이 파일을 복사해 IDEAS만 바꾸면 된다. 실행: python compare.py idea_example
여기 적은 네 가지는 이미 시험해서 채택하지 않은 규칙이다."""
import pandas as pd

from compare import band


def below_ma250(D, t, j, p): return band(0., D, t, j, p)


def market_up(D, t, j, r):
    """코스닥이 200일선 위인 날의 신호만 산다."""
    q = pd.Series(D.index["KOSDAQ"].ffill().to_numpy()); return ~(q < q.rolling(200).mean()).to_numpy()[t]


IDEAS = {
    "250일선 아래면 매도": dict(leave=below_ma250),
    "코스닥 200일선 위에서만 매수": dict(keep=market_up),
    "종목 20개": dict(slots=20),
    "상단선 1.3σ": dict(signal=dict(k=1.3)),
}
