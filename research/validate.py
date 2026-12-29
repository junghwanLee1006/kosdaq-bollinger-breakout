"""엔진 검증: 지수 재현, 밴드 독립 재계산, 거래 재현, 자산 회계, 미래참조 여부."""
import _root
import math

import numpy as np
import pandas as pd

from build_cache import connect
from engine import COMMISSION, Data, Exit, SLIPPAGE, all_trades, portfolio

D = Data()
sig = D.signals()
rng = np.random.default_rng(1)
fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(("통과" if ok else "실패"), name, info)


# 1) 전 종목 시총가중 수익률이 KOSPI/KOSDAQ 지수를 재현하는가 (수정주가 검증)
r = D.aclose[1:] / D.aclose[:-1] - 1
w = D.mcap[:-1]
common = np.array([t.endswith("0") for t in D.tickers])
for name, m in (("KOSPI", ~D.kosdaq[:-1]), ("KOSDAQ", D.kosdaq[:-1])):
    ok = np.isfinite(r) & np.isfinite(w) & m & common
    mine = np.where(ok, r * w, 0).sum(1) / np.where(ok, w, 0).sum(1)
    idx = D.index[name].pct_change().to_numpy()[1:]
    c = np.corrcoef(mine, idx)[0, 1]
    check(f"{name} 지수 재현", c > .99, f"상관 {c:.4f}, 연환산 차이 {(mine.mean() - idx.mean()) * 24500:.2f}%p")

# 2) 원본 DB에서 직접 읽어 밴드와 신호를 순수 파이썬으로 재계산
db = connect("krx.sqlite3")
t, j = np.nonzero(sig)
bad = n = 0
for q in rng.choice(len(t), 60, replace=False):
    tt, jj = t[q], j[q]
    rows = db.execute("SELECT close, change_krw FROM daily_prices WHERE ticker=? AND trade_date<=? ORDER BY trade_date DESC LIMIT 251",
                      (D.tickers[jj], str(D.dates[tt])[:10])).fetchall()[::-1]
    px = [1.0]
    for (c0, _), (c1, ch) in zip(rows, rows[1:]):
        px.append(px[-1] * c1 / (c1 - ch))
    def up(x):
        mu = sum(x) / 250
        return mu + 1.39 * math.sqrt(sum((v - mu) ** 2 for v in x) / 250)
    n += 1
    bad += not (px[-1] > up(px[1:]) and px[-2] <= up(px[:-1]) * (1 + 1e-9))
check("밴드·신호 독립 재계산", bad <= 1, f"{n - bad}/{n} 일치 (정지 재개 보정 종목은 차이 가능)")

# 3) 포트폴리오 회계: 초기자금 + 거래손익 = 최종자산
eq, tr = portfolio(D, sig, Exit(trail=.3), "2011-01-10", "2026-12-07", rank="value")
pnl = (tr.w * (tr.px_out / tr.px_in - 1)).sum()
check("자산 회계", abs(1 + pnl - eq.iloc[-1]) < 1e-6 * max(1, eq.iloc[-1]), f"{1 + pnl:.6f} vs {eq.iloc[-1]:.6f}")

# 4) 벡터 엔진의 청산일을 하루씩 도는 느린 루프로 재현
a = all_trades(D, sig, Exit(trail=.3), "2011-01-10", "2018-12-31")
bad = 0
for _, x in a[a.closed].sample(300, random_state=0).iterrows():
    jj, peak = int(x.j), 0.0
    for d in range(int(x.t_in), int(x.t_out)):
        peak = max(peak, D.aclose[d, jj])
        if D.aclose[d, jj] < peak * .7:
            break
    ex_ok = all(not np.isfinite(D.aopen[k, jj]) or D.pend[k, jj] or D.ahigh[k, jj] == D.alow[k, jj] for k in range(d + 1, int(x.t_out)))
    delisted = not np.isfinite(D.aclose[int(x.t_out) + 1, jj])
    bad += not ((D.aclose[d, jj] < peak * .7 and ex_ok) or delisted)
    bad += abs(x.px_in - D.aopen[int(x.t_in), jj] * (1 + SLIPPAGE) * (1 + COMMISSION)) > 1e-9 * x.px_in
check("청산 시점 재현", bad == 0, f"불일치 {bad}")

# 4-2) 정지 재개일 보정 후 비현실적 상승이 남아 있지 않은가
with np.errstate(invalid="ignore"):
    mx = np.nanmax(np.where(D.eligible[:-1] & (D.val20[:-1] >= 1e9), r, np.nan))
full = all_trades(D, sig, Exit(band=0, trail=.25), "2011-01-10", "2026-12-07")
hi = max(np.nanmax(r[x.t_in:x.t_out, x.j]) for x in full.itertuples() if x.t_out > x.t_in)
check("보유 중 일간 상승률", hi <= 2 and mx <= .31, f"보유 종목 최대 {hi:.0%}(정지 재개일은 제한폭 없음), 유동성 종목 최대 {mx:.0%}")

# 5) 미래참조: 2016년 이후 데이터를 지워도 그 전 신호·자산이 같은가
cut = D.day("2016-01-04")
eq1, _ = portfolio(D, sig, Exit(trail=.3), "2011-01-10", "2015-12-30", rank="value")
for f in ("aclose", "aopen", "ahigh", "alow", "ma250", "sd250", "val20"):
    v = getattr(D, f).copy(); v[cut + 1:] = 12345.0; setattr(D, f, v)
eq2, _ = portfolio(D, D.signals(), Exit(trail=.3), "2011-01-10", "2015-12-30", rank="value")
check("미래참조 없음", np.allclose(eq1, eq2), f"최대차 {np.abs(eq1 - eq2).max():.2e}")
print("실패", fails)
