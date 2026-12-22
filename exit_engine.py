"""가격 도달 매도(익절·손절·추적손절) 엔진. 장중 고가/저가가 기준가에 닿으면 체결한다.

체결 가정: 손절은 min(시가, 손절가)에 슬리피지, 익절은 지정가이므로 max(시가, 목표가). 같은 날 둘 다 닿으면 손절 우선
(시가가 이미 목표가 이상이면 익절). 기준가는 모두 전날까지의 정보로 정한다. 하한가 잠김·거래정지·신주 미상장이면 다음 매매 가능일 시가.
"""
import numpy as np

from engine import COMMISSION
from final_strategy import SLIP, SLOTS, signal


class Trades:
    def __init__(self, D, start="2011-01-10", sig=None):
        s = signal(D) if sig is None else sig
        t, j = np.nonzero(s)
        k = (t >= D.day(start)) & (t < D.T - 1)
        self.D, self.t, self.j, self.i = D, t[k], j[k], t[k] + 1
        i, j = self.i, self.j
        self.o0 = D.aopen[i, j]
        self.buyable = np.isfinite(self.o0) & (D.rawopen[i, j] < D.base[i, j] * (1 + D.lim[i] - .005))
        locked = (D.ahigh == D.alow) & (D.rawopen <= D.base * (1 - D.lim + .005)[:, None])
        self.ok = np.isfinite(D.aopen) & ~D.pend & ~locked
        r = np.stack([D.aclose[self.t - q, j] / D.aclose[self.t - q - 1, j] - 1 for q in range(20)])
        self.v = r.std(0, ddof=1)                      # 신호일까지 20일 일간 변동성
        self.win = {}

    def window(self, n, W):
        """매수일부터 W일간의 O/H/L/C와 전날 밴드. 첫 창은 재사용한다."""
        if n is None and W in self.win:
            return self.win[W]
        i, j = (self.i, self.j) if n is None else (self.i[n], self.j[n])
        x = i[:, None] + np.arange(W)
        c, D = np.minimum(x, self.D.T - 1), self.D
        g = lambda A, d=0: np.where(x < D.T, A[c - d, j[:, None]], np.nan)
        w = dict(O=g(D.aopen), H=g(D.ahigh), L=g(D.alow), C=g(D.aclose), ma=g(D.ma250, 1), sd=g(D.sd250, 1), ok=(x < D.T) & self.ok[c, j[:, None]], end=x >= D.T)
        if n is None:
            self.win[W] = w
        return w

    def exits(self, tp=None, sl=None, trail=None, arm=None, hi=None, lo=None, vtp=None, vsl=None, days=None, mode="touch", slip=SLIP):
        """각 신호의 매도일, 순매도가(비용 차감), 시가 청산이라 같은 날 새 종목을 살 수 있는지 여부, 청산 여부."""
        N, D = len(self.t), self.D
        tout, pout, known, closed, kind = np.full(N, D.T), np.full(N, np.nan), np.zeros(N, bool), np.zeros(N, bool), np.full(N, "보유중", object)
        todo = np.flatnonzero(self.buyable)
        for W in (250, 750, 2000, D.T):
            if not len(todo):
                break
            rest = []
            size = len(todo) if W == 250 else max(100, 600_000 // W)      # 긴 창은 나눠서 메모리를 제한
            for part in (todo[a:a + size] for a in range(0, len(todo), size)):
                full = W == 250
                w = self.window(None if full else part, W)
                rows = part if full else np.arange(len(part))
                O, H, L, C, ok, end = (w[q][rows] for q in ("O", "H", "L", "C", "ok", "end"))
                o0, v = self.o0[part][:, None], self.v[part][:, None]
                St, Tg = np.full(O.shape, -np.inf), np.full(O.shape, np.inf)
                if sl is not None:
                    St = np.maximum(St, o0 * (1 - sl))
                if vsl is not None:
                    St = np.maximum(St, o0 * np.maximum(1 - vsl * v, .01))
                if trail is not None:
                    pk = np.maximum.accumulate(np.concatenate([o0, np.where(np.isfinite(C), C, -np.inf)[:, :-1]], axis=1), axis=1)
                    St = np.maximum(St, np.where(pk >= o0 * (1 + (arm or 0)), pk * (1 - trail), -np.inf))
                if lo is not None:
                    St = np.maximum(St, w["ma"][rows] + lo * w["sd"][rows])
                if tp is not None:
                    Tg = np.minimum(Tg, o0 * (1 + tp))
                if vtp is not None:
                    Tg = np.minimum(Tg, o0 * (1 + vtp * v))
                if hi is not None:
                    Tg = np.minimum(Tg, w["ma"][rows] + hi * w["sd"][rows])
                with np.errstate(invalid="ignore"):
                    hs, ht = (L <= St, H > Tg) if mode == "touch" else (C <= St, C >= Tg)
                hit = hs | ht
                if days is not None:
                    hit[:, days - 1] = True
                dead = ~np.isfinite(C) & ~end
                kd = np.where(dead.any(1), dead.argmax(1), W)            # 상장폐지된 첫날
                kh = np.where(hit.any(1), hit.argmax(1), W)
                for q, n in enumerate(part):
                    k, i, j = kh[q], self.i[n], self.j[n]
                    if k < kd[q]:
                        if mode == "touch" and (hs[q, k] or ht[q, k]) and ok[q, k]:
                            o = O[q, k]
                            if o >= Tg[q, k]:
                                px, kind[n] = o, "익절"
                            elif hs[q, k]:
                                px, kind[n] = min(o, St[q, k]) * (1 - slip), "손절"
                            else:
                                px, kind[n] = Tg[q, k], "익절"
                            x = i + k
                        else:
                            x = i + k + 1
                            while x < D.T and np.isfinite(D.aclose[x, j]) and not self.ok[x, j]:
                                x += 1
                            kind[n] = "손절" if hs[q, k] else "익절" if ht[q, k] else "기간"
                            if x >= D.T:
                                continue
                            if np.isfinite(D.aclose[x, j]):
                                px, known[n] = D.aopen[x, j] * (1 - slip), True      # 전날까지 매도가 정해진 시가 청산
                            else:
                                x -= 1
                                px = D.aclose[x, j] * (1 - slip)
                    elif kd[q] < W:
                        x, kind[n] = i + kd[q] - 1, "상장폐지"
                        px = D.aclose[x, j] * (1 - slip)
                    elif W < D.T and i + W < D.T:
                        rest.append(n)
                        continue
                    else:
                        kind[n] = "보유중"
                        continue
                    tout[n], pout[n], closed[n] = x, px * (1 - COMMISSION - D.tax[x]), True
            todo = np.array(rest, int)
        return tout, pout, known, closed, kind

    def trade_returns(self, ex, slip=SLIP):
        """종목당 한 번에 한 포지션만 갖는 거래 목록(인덱스, 수익률)."""
        tout, pout, _, closed, _ = ex
        e = self.o0 * (1 + slip) * (1 + COMMISSION)
        last, keep = {}, []
        for n in range(len(self.t)):
            if self.buyable[n] and self.t[n] >= last.get(self.j[n], -1):
                keep.append(n); last[self.j[n]] = tout[n]
        keep = np.array(keep)
        px = np.where(closed, pout, self.D.aclose[-1, self.j])
        return keep, px[keep] / e[keep] - 1

    def simulate(self, ex, seed=0, slots=SLOTS, skip=.3, slip=SLIP, end=None, rank=None):
        """동일비중 포트폴리오의 일별 자산. rank를 주면 그 값이 큰 순서로 산다(검증용)."""
        D, (tout, pout, known, _, _), rng = self.D, ex, np.random.default_rng(seed)
        T = D.T if end is None else D.day(end, "right")
        t0 = D.day("2011-01-10")
        cf, hv, cash, pos = np.zeros(D.T + 1), np.zeros(D.T + 1), 1.0, {}
        ut, st = np.unique(self.t, return_index=True)
        st = np.append(st, len(self.t))
        for a, t in enumerate(ut):
            if t >= T - 1:
                break
            for j in [j for j, p in pos.items() if tout[p[0]] <= t]:
                n, q = pos.pop(j)
                cash += q * pout[n]
            c = np.arange(st[a], st[a + 1])
            out = [j for j, p in pos.items() if known[p[0]] and tout[p[0]] == t + 1]
            free = slots - len(pos) + len(out)
            if free <= 0:
                continue
            if skip:
                c = c[rng.random(len(c)) >= skip]
            c = c[[self.j[n] not in pos for n in c]] if len(c) else c
            if not len(c):
                continue
            val = cash + sum(q * D.aclose[t, j] for j, (n, q) in pos.items())
            for j in out:
                n, q = pos.pop(j)
                cash += q * pout[n]
            c = c[np.argsort(rng.random(len(c)) if rank is None else -rank[t, self.j[c]], kind="stable")][:free]
            for n in c:
                amt = val / slots
                if cash < amt * .2:
                    break
                if self.buyable[n]:
                    amt = min(amt, cash)
                    q = amt / (self.o0[n] * (1 + slip) * (1 + COMMISSION))
                    cash -= amt
                    i, j, x = self.i[n], self.j[n], tout[n]
                    pos[j] = (n, q)
                    cf[i] -= amt
                    hv[i:min(x, D.T)] += q * D.aclose[i:min(x, D.T), j]
                    if x < D.T:
                        cf[x] += q * pout[n]
        return (1 + np.cumsum(cf) + hv)[t0:T]
