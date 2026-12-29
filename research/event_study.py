"""돌파 신호 이후 수익률을 같은 날 같은 유니버스 평균과 비교한다."""
import _root
import numpy as np
import pandas as pd

from engine import Data

D = Data()
u, s = D.universe(), D.signals()
print("연도별 신호 수 / 일평균 유니버스 종목 수")
y = D.dates.year
print(pd.DataFrame({"signals": pd.Series(s.sum(1)).groupby(y).sum(), "universe": pd.Series(u.sum(1)).groupby(y).mean().round()}).T.to_string())
c = pd.DataFrame(D.aclose).ffill().to_numpy()      # 상장폐지 후에는 마지막 가격 유지
o = D.aopen
rows = []
for h in (5, 20, 60, 120, 250):
    fwd = np.full(c.shape, np.nan)
    fwd[:-h - 1] = c[h + 1:] / o[1:-h] - 1          # 다음날 시가 매수, h일 뒤 종가
    uni = np.where(u, fwd, np.nan)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        base = np.nanmean(uni, axis=1)
    for lab, a, b in (("2011-2018", "2011", "2018-12-31"), ("2019-2026", "2019", "2026-12-31")):
        m = np.zeros(D.T, bool); m[D.day(a):D.day(b, "right")] = True
        t, j = np.nonzero(s & m[:, None])
        r = fwd[t, j]; ok = np.isfinite(r); t, r = t[ok], r[ok]; e = r - base[t]
        # 월별 평균으로 묶어 t값 계산(겹치는 보유기간이 있어 h>20은 과대평가될 수 있음)
        mth = pd.Series(e).groupby(D.dates[t].to_period("M")).mean()
        rows.append((h, lab, len(r), r.mean() * 100, np.median(r) * 100, (r > 0).mean() * 100, base[t].mean() * 100, e.mean() * 100, np.median(e) * 100, mth.mean() / mth.std() * len(mth) ** .5))
print(pd.DataFrame(rows, columns=["보유일", "기간", "n", "평균%", "중앙값%", "승률%", "유니버스평균%", "초과평균%", "초과중앙값%", "월별t"]).round(2).to_string(index=False))
