"""주문 목록 프로그램(orders.py)이 백테스트(final_strategy3.py)와 같은 판단을 하는지 확인한다.
  python research/orders_check.py                       날마다 orders의 판단만으로 처음부터 다시 매매해, 거래와 잔고가 백테스트와 같은지 본다(약 30초)
  python research/orders_check.py 2026-12-07 ...        그날까지의 시세만 수집기에서 새로 읽어 만든 목록이, 그날 저녁 백테스트의 판단과 같은지 본다(하루에 1~2분)
  환경 변수 RETRAIN=1을 주면 그 해의 모델까지 새로 학습해 견준다(약 5분).
날짜는 2026-12-07까지만 쓴다. 그 뒤의 자료는 나중의 평가를 위해 남겨 둔다."""
import _root
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def replay(stop=None):
    """orders의 quits, decide, allot만으로 매매한다. stop: 그날 저녁까지만 하고 (현금, 보유 수량, 짝, 팔 종목)을 돌려준다."""
    import final_strategy3 as F
    import orders as O
    from engine import COMMISSION
    D = F.Data(); S, H = F.candidates(D), F.scores(D); C = D.aclose; no = lambda t, j: not np.isfinite(D.aopen[t, j]); a, b = D.day(F.PERIODS["전체"][0]), stop or D.day(F.PERIODS["전체"][1], "right") - 1
    up, dn = (lambda t, j: D.rawclose[t, j] >= D.base[t, j] * (1 + D.lim[t] - .005)), (lambda t, j: D.rawclose[t, j] <= D.base[t, j] * (1 - D.lim[t] + .005)); buy, sell = (1 + F.SLIP) * (1 + COMMISSION), lambda t, j: C[t, j] * (1 - F.SLIP) * (1 - COMMISSION - D.tax[t])
    N = F.absent(D); cash, own, since, pairs, quit_, amount, eq, L, kinds = 1., {}, {}, [], [], 0., [], [], {}
    def out_(j, t): nonlocal cash; cash += own.pop(j) * sell(t, j); L.append((j, since.pop(j), t))
    for t in range(a, b + 1):
        locked = lambda o: no(t, o) or D.pend[t, o] or dn(t, o); gone = [j for j in quit_ if not locked(j)]; room = O.SLOTS - len(own) + len(gone); have = cash
        for j in gone: out_(j, t); kinds[O.QUIT] = kinds.get(O.QUIT, 0) + 1
        bad = {j for j, o in pairs if no(t, j) or D.aopen[t, j] > C[t - 1, j] * (1 + F.GAP) or up(t, j) or (o is not None and locked(o))}
        for what, j, o, m in O.allot(pairs, have, amount, bad, room=room):
            kinds[what] = kinds.get(what, 0) + 1
            if what in (O.SWITCH, O.SELL): out_(o, t)
            if what in (O.SWITCH, O.BUY): own[j] = m / (C[t, j] * buy); since[j] = t; cash -= m
        amount = (cash + sum(q * C[t, j] for j, q in own.items())) / (F.SLOTS + F.SPARE); eq.append(amount * (F.SLOTS + F.SPARE))
        if t < D.T - 1:
            for j in [j for j in own if F.last(D, j, since[j]) <= t]: out_(j, t)                      # 상장폐지
        k = np.arange(*np.searchsorted(S[0], [t, t + 1])); k = [x for x in k if D.rawclose[t, S[1][x]] >= F.FLOOR and S[2][x] >= F.LOW and S[1][x] not in own]
        live = np.isfinite(D.aopen[t]); quit_ = O.quits(list(own), N[t], live); pairs = O.decide([int(S[1][x]) for x in k], [float(S[2][x]) for x in k], list(own), H[t], live, quit_)
    return D, S, H, np.array(eq), L, {j: since[j] for j in own}, kinds, cash, own, pairs, quit_


def days():
    import final_strategy3 as F
    D, S, H, eq, L, left, kinds, *_ = replay(); e, r, _ = F.account(D, S, H, *F.PERIODS["전체"]); c = r.closed.astype(bool)
    print("끝난 거래", len(L), "같음", sorted(L) == sorted(zip(r.j[c].astype(int), r.t_in[c].astype(int), r.t_out[c].astype(int))), "| 보유 중", len(left), "같음", left == dict(zip(r.j[~c].astype(int), r.t_in[~c].astype(int))), "| 잔고", len(eq), "일, 가장 큰 차이", float(np.abs(eq / e.to_numpy() - 1).max())); print("한 일", kinds)


def end_to_end(day):
    """백테스트의 그날 저녁 계좌를 1억원짜리로 옮겨 orders.py에 넣고, 새로 읽은 시세로 만든 목록과 점수를 견준다."""
    import json
    if "KRX_CACHE_DIR" not in os.environ:                                                             # 먼저 연구용 시세로 정답을 만든다
        import final_strategy3 as F
        D = F.Data(); t = D.day(day); D, S, H, *_, cash, own, pairs, quit_ = replay(t); f = lambda j: str(D.tickers[j]); R = np.load(F.CACHE / "ml_tj.npy", mmap_mode="r"); w = slice(*np.searchsorted(S[0], [t, t + 1]))
        k = 1e8 / (cash + sum(q * D.aclose[t, j] for j, q in own.items())); q = {f(j): int(q * D.aclose[t, j] * k // D.rawclose[t, j]) for j, q in own.items()}
        want = dict(day=day, cash=int(cash * k), own=q, pairs=[[None, f(j)] for j in quit_] + [[f(j), None if o is None else f(o)] for j, o in pairs], avg={f(j): float(H[t, j]) for j in own}, none={f(j): min(int(F.absent(D)[t, j]), 5) for j in own}, now={f(j): float(s) for j, s in zip(S[1][w], S[2][w])})
        r = subprocess.run([sys.executable, __file__, "one"], input=json.dumps(want), text=True, encoding="utf-8", env=os.environ | dict(KRX_CACHE_DIR=str(F.CACHE / f"live_check_{day}"), PYTHONIOENCODING="utf-8")); shutil.rmtree(F.CACHE / f"live_check_{day}"); return r.returncode             # 하루에 2GB쯤 되는 시험용 시세는 지운다
    import orders as O
    want = json.loads(sys.stdin.read()); O.refresh(want["day"]); S = O.Short(); D = S.D; assert str(D.dates[-1].date()) == want["day"] <= "2026-12-07"; assert O.hole(D) is None
    folder = O.CACHE / "models" if os.environ.get("RETRAIN") else None; now, avg, none = O.scores(S, folder); code = {c: j for j, c in enumerate(D.tickers)}; V = O.report(S, want["cash"], want["own"], folder=folder)
    got = [[x["buy"] and x["buy"]["code"], x["sell"] and x["sell"]["code"]] for x in V["todo"]]; gap = lambda x, v: max((abs(float(v[code[c]]) - s) for c, s in x.items()), default=0.)
    print(want["day"], "살 종목과 팔 종목 같음", got == want["pairs"], got, "| 점수 차이 신호", gap(want["now"], now), "보유", gap(want["avg"], avg), "점수 없는 날", gap(want["none"], none)); print(O.words(V))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["one"]: end_to_end(None)
    elif a: assert max(a) <= "2026-12-07"; [end_to_end(x) for x in a]
    else: days()
