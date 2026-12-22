"""단기매매 연구용 공통 함수. t일 종가까지의 정보로 고르고, t일 종가 또는 t+1일 시가에 사서 며칠 안에 판다."""
import numpy as np
import pandas as pd

from engine import COMMISSION, Data

SLIP = .002


def bfill(a):
    """각 날짜 이후(당일 포함) 처음 나오는 유효값과 그 날짜."""
    n = len(a); i = np.where(np.isfinite(a), np.arange(n)[:, None], n)
    i = np.minimum.accumulate(i[::-1], axis=0)[::-1]
    return np.where(i < n, np.take_along_axis(a, np.minimum(i, n - 1), 0), np.nan), i


def lag(a, n):
    out = np.full_like(a, np.nan); out[n:] = a[:-n]
    return out


class Short:
    def __init__(self):
        D = self.D = Data()
        C, O, H, L = D.aclose, D.aopen, D.ahigh, D.alow
        lim = D.lim[:, None]
        self.trade = np.isfinite(O)
        with np.errstate(all="ignore"):
            self.up_lock = D.rawclose >= D.base * (1 + lim - .005)                 # 상한가 마감: 종가 매수 불가
            dn_lock = D.rawclose <= D.base * (1 - lim + .005)                      # 하한가 마감: 종가 매도 불가
            dn_open = (H == L) & (D.rawopen <= D.base * (1 - lim + .005))
            self.can_open = self.trade & (D.rawopen < D.base * (1 + lim - .005))
        last = pd.DataFrame(C).ffill().to_numpy()                                  # 상장폐지 시 마지막 종가
        so = np.where(self.trade & ~D.pend & ~dn_open, O, np.nan)
        sc = np.where(self.trade & ~D.pend & ~dn_lock, C, np.nan)
        self.so, self.so_i = bfill(so); self.sc, self.sc_i = bfill(sc)
        self.last = last
        self.C, self.O, self.H, self.L = C, O, H, L
        self.U = D.universe(min_value=1e9, min_price=1000) & self.trade            # 단기매매라 거래대금 10억 이상
        self.K = np.where(D.kosdaq, 1.65, 1.56)
        with np.errstate(all="ignore"):
            self.up = D.ma250 + self.K * D.sd250
            self.z = (C - D.ma250) / D.sd250
            self.above = C > self.up
            self.r1 = C / pd.DataFrame(C).shift().to_numpy() - 1
        self.brk = np.zeros_like(self.above); self.brk[1:] = self.above[1:] & (C[:-1] <= self.up[:-1])
        self.brk &= self.U

    def ret(self, t, j, entry, exit_, h, slip=SLIP):
        """entry: 'C'=t일 종가, 'O'=t+1일 시가. exit_: 'O'/'C', h: 신호일로부터 며칠 뒤."""
        D, T = self.D, self.D.T
        x = t + h; ok = x < T
        x = np.minimum(x, T - 1)
        if entry == "C":
            p, buy = self.C[t, j], ~self.up_lock[t, j] & self.trade[t, j]
        else:
            n = np.minimum(t + 1, T - 1); p, buy = self.O[n, j], self.can_open[n, j]
        a, i = (self.so, self.so_i) if exit_ == "O" else (self.sc, self.sc_i)
        q, d = a[x, j], np.minimum(i[x, j], T - 1)
        q = np.where(np.isfinite(q), q, self.last[T - 1, j])
        r = q * (1 - slip) * (1 - COMMISSION - D.tax[d]) / (p * (1 + slip) * (1 + COMMISSION)) - 1
        return np.where(ok & buy, r, np.nan)


def summ(r, month):
    """거래 평균과, 월별 평균으로 계산한 t값."""
    k = np.isfinite(r); r, month = r[k], month[k]
    if len(r) < 30:
        return dict(n=len(r), avg=np.nan, t=np.nan, win=np.nan)
    m = pd.Series(r).groupby(month).mean()
    return dict(n=len(r), avg=r.mean() * 100, t=m.mean() / m.std() * len(m) ** .5, win=(r > 0).mean() * 100)
