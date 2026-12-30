"""현금이 모자라 교체가 막히는 결점을 고친다. 지금은 살 현금이 정한 금액의 20%도 없으면 교체를 취소한다. 현금이 바닥나면 교체를 못 하고, 교체를 못 하니 현금도 생기지 않아 계좌가 잠긴다.
실행: python compare.py idea_short full | python research/idea_short.py (계좌가 잠기는 일이 없어지는지, 약 40초)
고치는 방법: 현금이 모자란 날에는 약한 종목을 먼저 팔고, 새 종목은 하루 뒤에 사거나(다음 날) 사지 않고 다음 신호로 채운다(팔기만).
통과 기준(결과를 보기 전에 정했다): 수익을 늘리려는 것이 아니라 드문 사고를 막는 것이므로, 숫자를 흔든 계좌 200개에서 어느 기간에도 연 수익률이 0.5%p 넘게, 최대 하락이 1%p 넘게 나빠지지 않고, 잠긴 계좌가 없어져야 한다.
  여럿이 통과하면 손으로 하기 쉬운 '팔기만'을 먼저 고른다. 단, '다음 날'이 두 기간 이상에서 1%p 넘게 나으면 그쪽을 고른다.
결과(2026-12-30): '팔기만' 통과. 연 수익률 18.2/19.4/15.3%(지금 18.4/19.5/15.5), 최대 하락 -20.3/-40.9/-23.9%(지금 -20.1/-40.5/-23.7). 1년에 세 번쯤 쓰인다. 계좌 120개 중 하나 있던 잠김(2022-02-28부터 87거래일 거래 없음)이 풀린다.
  '다음 날'은 탈락(18.1/18.9/14.8), 절반 기준도 탈락(18.0/18.9/14.4). 남은 40일 넘는 공백은 현금 때문이 아니라 보유 종목보다 충분히 나은 신호가 없어서 생긴다.
  2026-12-30에 '팔기만'을 확정 규칙으로 바꿨다. 아래 IDEAS는 예전 규칙과 견주는 것만 남겼다. 떨어진 방법의 코드와 results_idea_short.csv는 커밋 d9e85ec에 있다.
  compare.py의 '탈락' 표시는 수익이나 위험이 크게 좋아져야 통과하는 일반 기준이라 여기에는 쓰지 않는다."""
IDEAS = {"모자라면 교체 취소(예전 규칙)": dict(cancel=True)}


def one(k):
    """거래가 끊긴 가장 긴 기간(거래일)과 성과."""
    import numpy as np
    import final_strategy3 as F
    D = F.Data(); S, H = F.candidates(D), F.scores(D); o = []
    for s in k:
        for n, kw in ({"지금": {}} | IDEAS).items():
            e, r, _ = F.account(D, S, H, *F.PERIODS["전체"], skip=.3, seed=s, **kw); t = np.unique(np.r_[r.t_in, r.t_out[r.closed.astype(bool)], D.T - 1]); i = int(np.diff(t).argmax()); o.append((n, s, int(np.diff(t).max()), str(D.dates[t[i]].date()), (e.iloc[-1] ** (245 / len(e)) - 1) * 100, len(r)))
    return o


if __name__ == "__main__":
    import _root
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.width", 200)
    with ProcessPoolExecutor(12) as ex: t = pd.DataFrame([x for o in ex.map(one, [range(i, i + 10) for i in range(0, 120, 10)]) for x in o], columns=["방법", "계좌", "거래 없던 날", "시작", "연수익", "거래"])
    print(t.groupby("방법", sort=False).agg(가장긴공백=("거래 없던 날", "max"), 공백40일넘는계좌=("거래 없던 날", lambda x: (x > 40).sum()), 연수익=("연수익", "mean"), 거래=("거래", "mean")).round(2).to_string()); print(t[t.계좌 == t.loc[t[t.방법 == "지금"]["거래 없던 날"].idxmax(), "계좌"]].round(2).to_string(index=False))
