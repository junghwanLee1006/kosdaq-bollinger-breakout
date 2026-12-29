"""물타기(하락 시 추가 매수) 계좌 모의 운용. 여러 시드를 한꺼번에 하루씩 진행한다.

예산: 종목당 예산 = 자산/base. weights[0]만큼 처음 사고, 첫 매수가 대비 levels만큼 내리면 weights[k]만큼 더 산다.
reserve=True면 추가 매수할 돈을 미리 떼어 두고, False면 그때 남은 현금으로 산다(없으면 못 산다).
익절은 평균단가 기준. 손절은 첫 매수가('first') 또는 평균단가('avg') 기준. 체결 규칙은 exit_engine과 같다.
같은 날 추가 매수와 익절이 모두 가능하면 순서를 알 수 없으므로 그날은 익절하지 않는다."""
import _root
import numpy as np

from engine import COMMISSION
from final_strategy import SLIP


class Book:
    def __init__(self, D, sig):
        self.D, self.sig = D, sig
        with np.errstate(all="ignore"):
            locked = (D.ahigh == D.alow) & (D.rawopen <= D.base * (1 - D.lim + .005)[:, None])
            self.ok = np.isfinite(D.aopen) & ~D.pend & ~locked
            self.can = np.isfinite(D.aopen) & (D.rawopen < D.base * (1 + D.lim - .005)[:, None])
        self.cand = [np.flatnonzero(r) for r in sig]

    def run(self, tp, sl, levels=(), weights=(1.,), stop="first", names=20, base=20, reserve=True, days=None, seeds=12, skip=.3, slip=SLIP, rank=None, start="2011-01-10"):
        D, ok, can = self.D, self.ok, self.can
        O_, H_, L_, C_ = D.aopen, D.ahigh, D.alow, D.aclose
        w, K = np.array(weights), len(levels)
        rest = np.append(1 - np.cumsum(w), 0)                         # k번 추가 뒤 남은 예약 비율
        sh = (seeds, names); J = np.full(sh, -1); P0, Q, Raw, Sp, B, Un = (np.zeros(sh) for _ in range(6)); A, I0 = np.zeros(sh, int), np.zeros(sh, int); F = np.zeros(sh, bool)
        cash, eq = np.ones(seeds), np.ones(seeds); s0 = D.day(start); curve, expo, rec = [eq.copy()], [], []
        rng = [np.random.default_rng(q) for q in range(seeds)]; buy, sell = (1 + slip) * (1 + COMMISSION), 1 - COMMISSION

        def close(m, px, i, kind):
            r, c = np.nonzero(m)
            if len(r):
                p = Q[r, c] * px[r, c] * (sell - D.tax[i]); np.add.at(cash, r, p)
                rec.append(np.column_stack([r, J[r, c], I0[r, c], np.full(len(r), i), A[r, c], p - Sp[r, c], Sp[r, c], B[r, c], np.full(len(r), kind)]))
                J[r, c] = -1; Q[r, c] = 0; F[r, c] = False

        for i in range(s0 + 1, D.T):
            h = J >= 0; c = C_[i][J]; dead = h & ~np.isfinite(c)
            if dead.any():
                close(dead, C_[i - 1][J] * (1 - slip), i - 1, 3)
            Jb = J.copy()                                              # 오늘 시가에 판 종목은 오늘 다시 사지 않는다
            h = J >= 0; go = h & (F | ((i - I0 >= days) if days else False)) & ok[i][J]
            if go.any():
                close(go, O_[i][J] * (1 - slip), i, 2)
            cd = self.cand[i - 1]
            if len(cd):
                for s in range(seeds):
                    slot = np.flatnonzero(J[s] < 0)
                    if not len(slot):
                        continue
                    c = cd[rng[s].random(len(cd)) >= skip] if skip else cd
                    c = c[~np.isin(c, Jb[s])]
                    if not len(c):
                        continue
                    c = c[np.argsort(rng[s].random(len(c)) if rank is None else -rank[i - 1, c], kind="stable")][:len(slot)]
                    av = cash[s] - ((B[s] * rest[A[s]])[J[s] >= 0].sum() if reserve else 0.); z = 0
                    for j in c:
                        b = eq[s] / base; need = b if reserve else b * w[0]
                        if av < need * .2:
                            break
                        if can[i, j]:
                            g = min(1., av / need); b = b * g; a = b * w[0]; k = slot[z]; z += 1
                            J[s, k], P0[s, k], B[s, k], Sp[s, k], A[s, k], I0[s, k], F[s, k] = j, O_[i, j], b, a, 0, i, False
                            Q[s, k] = a / (O_[i, j] * buy); Raw[s, k] = Q[s, k] * O_[i, j]
                            cash[s] -= a; av -= b if reserve else a
            h = (J >= 0) & ~F; o, hi, lo = O_[i][J], H_[i][J], L_[i][J]; h &= np.isfinite(o); k_ok = ok[i][J]
            with np.errstate(all="ignore"):
                avg = Raw / Q; Tg = avg * (1 + tp)
                St = (P0 if stop == "first" else avg) * (1 - sl) if sl else np.full(sh, -np.inf)
                up = h & (hi > Tg) & (o >= Tg); gap = h & ~up & (o <= St); live = h & ~up & ~gap; added = np.zeros(sh, bool)
                for n in range(K):
                    lv = P0 * (1 - levels[n]); m = live & (A == n) & (lo <= lv)
                    if m.any():
                        a = B * w[n + 1]
                        if not reserve:
                            for s in np.flatnonzero(m.any(1)):       # 남은 현금 안에서만
                                for k in np.flatnonzero(m[s]):
                                    x = min(a[s, k], cash[s])
                                    if x < a[s, k] * .2:
                                        m[s, k] = False
                                    else:
                                        a[s, k] = x; cash[s] -= x
                        else:
                            cash -= np.where(m, a, 0).sum(1)
                        px = np.minimum(o, lv); q = np.where(m, a / (px * buy), 0)
                        Q += q; Raw += q * np.where(m, px, 0); Sp += np.where(m, a, 0); A += m; added |= m
                if added.any():
                    avg = Raw / Q; Tg = avg * (1 + tp)
                    if sl and stop == "avg":
                        St = avg * (1 - sl)
                hs = live & (lo <= St); ht = live & ~hs & ~added & (hi > Tg)
            F |= (up | gap | hs | ht) & ~k_ok
            for m, px, kind in ((up & k_ok, o, 1), (gap & k_ok, o * (1 - slip), 0), (hs & k_ok, np.minimum(o, St) * (1 - slip), 0), (ht & k_ok, Tg, 1)):
                if m.any():
                    close(m, px, i, kind)
            h = J >= 0; v = np.where(h, Q * np.where(h, C_[i][J], 0), 0).sum(1); eq = cash + v; curve.append(eq.copy()); expo.append((v / eq).mean())
        return np.array(curve).T, np.concatenate(rec), np.mean(expo)
