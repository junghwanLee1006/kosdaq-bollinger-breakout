"""시장 국면. 그날 종가까지의 자료로만 정한다."""
import numpy as np
import pandas as pd


def regimes(S, D, U, ma=120, vol=20, lead=60):
    """이름 → 날짜별 참/거짓. 상승장: 대상 종목 평균 지수가 120일선 위. 고변동: 20일 변동성이 지난 1년 중앙값보다 큼. 대형주 주도: 최근 60일 코스피가 대상 종목 평균보다 더 오름."""
    c = pd.DataFrame(S.C).ffill().to_numpy(); r = np.zeros(D.T)
    with np.errstate(all="ignore"): r[1:] = np.nan_to_num(np.nanmean(np.where(U[:-1], c[1:] / c[:-1] - 1, np.nan), axis=1))       # 전날 대상이던 종목의 평균 수익률
    x = pd.Series(np.cumsum(np.log1p(r))); v = pd.Series(r).rolling(vol).std(); k = np.log(pd.Series(D.index["KOSPI"].ffill().to_numpy()))
    return {"상승장": (x > x.rolling(ma).mean()).to_numpy(), "고변동": (v > v.rolling(245, min_periods=120).median()).to_numpy(), "대형주 주도": ((k - k.shift(lead)) > (x - x.shift(lead))).to_numpy()}
