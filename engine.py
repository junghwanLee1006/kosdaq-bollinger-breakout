"""볼린저밴드(250일, 1.39σ) 상단 돌파 전략 백테스트 엔진.

규칙: 신호는 t일 종가로 판단하고, 체결은 t+1일 시가로 한다(미래참조 없음).
"""
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from build_cache import CACHE

COMMISSION = 0.00015      # 편도 위탁수수료
SLIPPAGE = 0.001          # 편도 슬리피지 기본값
TAX = [("2010-01-01", .0030), ("2019-06-03", .0025), ("2021-01-01", .0023), ("2023-01-01", .0020),
       ("2024-01-01", .0018), ("2025-01-01", .0015), ("2026-01-01", .0020)]   # 매도세(농특세 포함)
LIMIT_CHANGE = "2015-06-15"   # 가격제한폭 15% -> 30%


class Data:
    def __init__(self):
        meta = json.load(open(CACHE / "meta.json", encoding="utf-8"))
        self.dates = pd.to_datetime(meta["dates"])
        self.tickers, self.names = np.array(meta["tickers"]), np.array(meta["names"], dtype=object)
        for f in CACHE.glob("m_*.npy"):
            setattr(self, f.stem[2:], np.asarray(np.load(f, mmap_mode="r")))
        self.index = pd.read_parquet(CACHE / "index.parquet")
        self.T, self.N = self.aclose.shape
        self.tax = np.zeros(self.T)
        for d, r in TAX:
            self.tax[self.dates >= d] = r
        self.lim = np.where(self.dates >= LIMIT_CHANGE, .30, .15)
        self._ma = {}

    def ma(self, n):
        if n == 250:
            return self.ma250
        if n not in self._ma:
            f = CACHE / f"sma_{n}.npy"
            if not f.exists():
                np.save(f, pd.DataFrame(self.aclose).rolling(n, min_periods=n).mean().to_numpy())
            self._ma[n] = np.asarray(np.load(f, mmap_mode="r"))
        return self._ma[n]

    def universe(self, min_value=1e9, min_price=1000):
        with np.errstate(invalid="ignore"):
            return self.eligible & (self.val20 >= min_value) & (self.rawclose >= min_price)

    def signals(self, k=1.39, **uni):
        with np.errstate(invalid="ignore"):
            above = self.aclose > self.ma250 + k * self.sd250
            below = self.aclose <= self.ma250 + k * self.sd250
        s = np.zeros_like(above)
        s[1:] = above[1:] & below[:-1]
        return s & self.universe(**uni)

    def day(self, s, side="left"):
        return int(self.dates.searchsorted(pd.Timestamp(s), side))


@dataclass
class Exit:
    """조건 중 하나라도 종가에 충족되면 다음 날 시가에 매도."""
    band: float | None = None     # 종가 < MA250 + band*σ
    ma: int | None = None         # 종가 < SMA(ma)
    trail: float | None = None    # 종가 < 보유 중 최고 종가*(1-trail)
    stop: float | None = None     # 종가 < 매수가*(1-stop)
    target: float | None = None   # 종가 > 매수가*(1+target)
    days: int | None = None       # 보유 거래일

    def __str__(self):
        return " ".join(f"{k}={v}" for k, v in self.__dict__.items() if v is not None)


def buyable(D, t, j):
    o = D.aopen[t, j]
    return np.isfinite(o) and D.rawopen[t, j] < D.base[t, j] * (1 + D.lim[t] - .005)   # 상한가 시가는 매수 불가


def sellable(D, t, j):
    if not np.isfinite(D.aopen[t, j]) or D.pend[t, j]:      # 거래정지, 또는 무상증자 신주 미상장
        return False
    locked = D.ahigh[t, j] == D.alow[t, j] and D.rawopen[t, j] <= D.base[t, j] * (1 - D.lim[t] + .005)
    return not locked


def exit_hit(ex, D, t, j, c, entry, peak, held, ma):
    return ((ex.band is not None and c < D.ma250[t, j] + ex.band * D.sd250[t, j])
            or (ma is not None and c < ma[t, j])
            or (ex.trail is not None and c < peak * (1 - ex.trail))
            or (ex.stop is not None and c < entry * (1 - ex.stop))
            or (ex.target is not None and c > entry * (1 + ex.target))
            or (ex.days is not None and held >= ex.days))


def portfolio(D, sig, ex, start, end, slots=20, rank="value", seed=0, regime=None, slip=SLIPPAGE, skip=0.0):
    """동일비중 slots개 포트폴리오. 반환: 일별 자산(시작=1), 거래내역.
    skip: 신호를 무작위로 놓칠 확률. 종목 추첨 운의 크기를 재는 데 쓴다."""
    a, b = D.day(start), D.day(end, "right") - 1
    ma = D.ma(ex.ma) if ex.ma else None
    rng = np.random.default_rng(seed)
    score = None if rank == "random" else rank_score(D, rank)
    cash, pos, trades, eq = 1.0, {}, [], np.empty(b - a + 1)
    buys, sells = [], set()
    C, O = D.aclose, D.aopen
    for t in range(a, b + 1):
        for j in list(sells):
            if sellable(D, t, j):
                p = pos.pop(j)
                px = O[t, j] * (1 - slip)
                cash += p["q"] * px * (1 - COMMISSION - D.tax[t])
                trades.append((j, p["t"], t, p["px"], px * (1 - COMMISSION - D.tax[t]), p["w"]))
                sells.discard(j)
        for j, amt in buys:
            if len(pos) >= slots or cash < amt * .2:
                break
            if j not in pos and buyable(D, t, j):
                amt = min(amt, cash)
                px = O[t, j] * (1 + slip) * (1 + COMMISSION)
                pos[j] = dict(q=amt / px, px=px, t=t, peak=C[t, j], w=amt)
                cash -= amt
        val = cash
        for j, p in list(pos.items()):
            c = C[t, j]
            val += p["q"] * c
            p["peak"] = max(p["peak"], c)
            if t < D.T - 1 and not np.isfinite(C[t + 1, j]):      # 상장폐지: 마지막 종가로 청산
                px = c * (1 - slip) * (1 - COMMISSION - D.tax[t])
                cash += p["q"] * px
                trades.append((j, p["t"], t, p["px"], px, p["w"]))
                pos.pop(j); sells.discard(j)
            elif exit_hit(ex, D, t, j, c, p["px"], p["peak"], t - p["t"] + 1, ma):
                sells.add(j)
        eq[t - a] = val
        free = slots - len(pos) + len(sells)
        buys = []
        if free > 0 and (regime is None or regime[t]):
            cand = np.flatnonzero(sig[t])
            if skip and len(cand):
                cand = cand[rng.random(len(cand)) >= skip]
            cand = cand[[j not in pos for j in cand]] if len(cand) else cand
            if len(cand):
                key = rng.random(len(cand)) if score is None else -score[t, cand]
                buys = [(j, val / slots) for j in cand[np.argsort(key, kind="stable")][:free]]
    for j, p in pos.items():                                        # 평가 청산
        trades.append((j, p["t"], b, p["px"], C[b, j], p["w"]))
    tr = pd.DataFrame(trades, columns=["j", "t_in", "t_out", "px_in", "px_out", "w"])
    return pd.Series(eq, D.dates[a:b + 1]), tr


def rank_score(D, rank):
    if rank == "value":
        return D.val20
    if rank == "small":
        return -D.mcap
    if rank == "large":
        return D.mcap
    f = CACHE / f"rank_{rank}.npy"
    if not f.exists():
        c = pd.DataFrame(D.aclose)
        if rank == "lowvol":
            s = -(D.sd250 / D.ma250)
        elif rank == "mom":
            s = (c.shift(20) / c.shift(250) - 1).to_numpy()
        else:
            raise ValueError(rank)
        np.save(f, np.nan_to_num(s, nan=-1e9))
    return np.asarray(np.load(f, mmap_mode="r"))


def all_trades(D, sig, ex, start, end, slip=SLIPPAGE):
    """자금 제약 없이 모든 신호를 따라간 거래(종목당 동시에 1포지션)."""
    a, b = D.day(start), D.day(end, "right") - 1
    ma = D.ma(ex.ma) if ex.ma else None
    C, O, out = D.aclose, D.aopen, []
    for j in np.flatnonzero(sig[a:b].any(axis=0)):
        c, free_from = C[:, j], 0
        alive = np.isfinite(c)
        for t0 in np.flatnonzero(sig[a:b, j]) + a:
            i = t0 + 1
            if t0 < free_from or i > b or not alive[i] or not buyable(D, i, j):
                continue
            gone = np.flatnonzero(~alive[i:b + 1])
            last = i + gone[0] - 1 if len(gone) else b
            p = c[i:last + 1]
            entry = O[i, j] * (1 + slip) * (1 + COMMISSION)
            hit = np.zeros(len(p), bool)
            if ex.band is not None:
                hit |= p < D.ma250[i:last + 1, j] + ex.band * D.sd250[i:last + 1, j]
            if ma is not None:
                hit |= p < ma[i:last + 1, j]
            if ex.trail is not None:
                hit |= p < np.maximum.accumulate(p) * (1 - ex.trail)
            if ex.stop is not None:
                hit |= p < entry * (1 - ex.stop)
            if ex.target is not None:
                hit |= p > entry * (1 + ex.target)
            if ex.days is not None:
                hit[ex.days - 1:] = True
            h = np.flatnonzero(hit)
            x, px, done = last, c[last], bool(len(gone))
            if len(h):
                k = i + h[0] + 1
                while k <= last and not sellable(D, k, j):
                    k += 1
                if k <= last:
                    x, px, done = k, O[k, j], True
            net = px * (1 - slip) * (1 - COMMISSION - D.tax[x])
            out.append((j, i, x, entry, net, done))
            free_from = x
    r = pd.DataFrame(out, columns=["j", "t_in", "t_out", "px_in", "px_out", "closed"])
    r["ret"] = r.px_out / r.px_in - 1
    r["days"] = r.t_out - r.t_in + 1
    return r


def stats(eq):
    r = eq.pct_change().dropna()
    yrs = len(eq) / 245.0
    dd = eq / eq.cummax() - 1
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    return dict(CAGR=cagr * 100, MDD=dd.min() * 100, Vol=r.std() * 245 ** .5 * 100,
                Sharpe=r.mean() / r.std() * 245 ** .5 if r.std() > 0 else 0.0, Calmar=cagr / -dd.min() if dd.min() < 0 else np.nan)


def trade_stats(ret, days):
    w, l = ret[ret > 0], ret[ret <= 0]
    return dict(n=len(ret), win=len(w) / len(ret) * 100, avg=ret.mean() * 100, med=ret.median() * 100,
                avg_win=w.mean() * 100, avg_loss=l.mean() * 100, PF=w.sum() / -l.sum(), days=days.mean())
