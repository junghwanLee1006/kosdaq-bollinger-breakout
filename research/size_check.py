"""계좌 크기마다 실제 체결 비용이 백테스트의 가정(한 번에 0.2%)에 맞는지, 주 단위로 사면 돈이 얼마나 남는지 어림한다. 지금 규칙으로 신호를 모두 본 계좌의 거래를 쓴다.
비용 = 호가 반 칸 + 20일 하루 변동성 × √(주문 금액 ÷ 하루 거래대금). 마감 동시호가의 체결량 자료가 없어 재 본 값이 아니라 어림이다.
실행: python research/size_check.py
결과(2026-12-30): 계좌 3천만원이면 한 번에 0.24%로 가정(0.2%)과 거의 같고, 연 수익률에서 0.5~0.6%p를 더 빼면 된다. 5천만원이면 1.2%p, 1억원이면 2.5%p다. 3천만원에서는 거래가 적은 종목을 피하거나 나눠 사는 규칙이 필요 없다."""
import _root
import numpy as np
import pandas as pd

import final_strategy3 as F


def tick(p, y):
    """코스닥 호가 단위. 2023년 1월 25일부터 바뀐 표를 2023년부터 쓴다."""
    a = np.select([p < 1000, p < 5000, p < 10000, p < 50000], [1, 5, 10, 50], 100); b = np.select([p < 2000, p < 5000, p < 20000, p < 50000, p < 200000, p < 500000], [1, 5, 10, 50, 100, 500], 1000); return np.where(y >= 2023, b, a)


if __name__ == "__main__":
    pd.set_option("display.width", 200); pd.set_option("display.unicode.east_asian_width", True); D = F.Data(); r = F.account(D, F.candidates(D), F.scores(D), *F.PERIODS["전체"])[1]; r = r[r.closed.astype(bool)]; yr = D.dates.year.to_numpy(); d = pd.DataFrame(D.aclose).pct_change(fill_method=None).rolling(20, min_periods=10).std().to_numpy(); V = pd.DataFrame(D.value).to_numpy(); o = []
    t = np.concatenate([r.t_in, r.t_out]).astype(int); j = np.concatenate([r.j, r.j]).astype(int); p = D.rawclose[t, j]; val = np.maximum(D.val20[t, j], 1e7); day = np.maximum(np.nan_to_num(V[t, j]), 1e6); w22 = yr[t] >= 2022; per = len(r) / ((r.t_out.max() - r.t_in.min()) / 245); buy = np.arange(len(t)) < len(r)
    for W in (1e7, 3e7, 5e7, 1e8, 2e8):
        x = W / 10; c = (tick(p, yr[t]) / p * .5 + np.nan_to_num(d[t, j], nan=.03) * np.sqrt(x / val)) * 100; left = 1 - np.floor(x / p[buy]) * p[buy] / x
        o.append({"계좌": f"{W / 1e4:,.0f}만원", "한 종목": f"{x / 1e4:,.0f}만원", "한 번의 비용%": c.mean(), "2022년부터": c[w22].mean(), "거래대금 5억 미만": c[val < 5e8].mean(), "연 수익률에서 뺄 것%p": (c.mean() - .2) * 2 * per * .1, "2022년부터%p": (c[w22].mean() - .2) * 2 * per * .1, "그날 거래대금의 1% 넘는 주문%": (x / day > .01).mean() * 100, "3% 넘는": (x / day > .03).mean() * 100, "주 단위로 남는 돈%": left.mean() * 100, "1주도 못 사는 종목%": (p[buy] > x).mean() * 100})
    print("한 해 매매", round(per), "번"); print(pd.DataFrame(o).round(2).to_string(index=False)); q = day[~buy]; print("팔 때 그날 거래대금(억): 하위 5%", round(np.quantile(q, .05) / 1e8, 2), "중앙", round(np.median(q) / 1e8, 1), "| 살 때 하위 5%", round(np.quantile(day[buy], .05) / 1e8, 2), "중앙", round(np.median(day[buy]) / 1e8, 1))
