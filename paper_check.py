"""모의 운용 엔진 점검. 과거 시세에 paper.py의 계좌 계산을 그대로 돌려 기존 백테스트와 대조하고, 두 전략의 성적을 같은 조건으로 비교한다. 실제 기록(paper/)은 읽거나 쓰지 않는다.
실행: python paper_check.py [시작일들]     예: python paper_check.py 2018-12-28 2021-12-30"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["KRX_CACHE_DIR"] = str(Path(__file__).resolve().parent / "cache")

import numpy as np
import pandas as pd

import ml_account as A
import paper as P
from build_cache import CACHE
from engine import COMMISSION

_G = {}


def init():
    M = P.Market(); D = M.D; tj = np.load(CACHE / "ml_tj.npy"); R = A.ranks([np.load(CACHE / f"ml_score_{h}.npy") for h in P.HORIZONS], tj, M.C.shape); M.rank = lambda t: R[t]; _G.update(M=M, R=R)


def replay(a):
    """draw: 돌파 종목 추첨 순서(0이면 실제 기록과 같은 순서)."""
    start, draw = a; M = _G["M"]; D = M.D; pick = P.pick_break
    if draw:
        def pick(M, t, a, g=np.random.default_rng(draw)): s, c = P.pick_break(M, t, a); return s, [c[k] for k in g.permutation(len(c))]
    P.PICK[P.BREAK] = (pick, False); st = P.advance(M, P.new(M, D.day(start)), "2000-01-01T00:00:00+09:00"); P.PICK[P.BREAK] = (P.pick_break, False)
    return start, draw, st


def same_as_backtest(start, st):
    """기본 모델의 거래(종목, 매수일, 매도일)를 ml_account.run과 비교한다. 그쪽은 소수점 주식을 사므로 고른 종목만 같으면 된다."""
    M, D = _G["M"], _G["M"].D; S = M.S; keep = S.O; S.O = M.px * M.adj; when = np.array([bool(x) for x in M.week_end]); when[D.day(start)] = True
    A._G.update(S=S, D=D, ok=M.ok, tick=A.tick_ratio(D), R=_G["R"], last=pd.DataFrame(S.C).ffill().to_numpy()); e, tr, s0 = A.run(names=P.SLOTS, sell=P.SELL, when=when, ticks=1, extra=.001, seeds=1, skip=0, start=start, money=P.MONEY, cap=P.CAP); S.O = keep
    a = {(D.tickers[int(j)], M.day(int(i0)), M.day(int(i1))) for _, i0, i1, j, *_ in tr}; b = {(o["코드"], o["매수일"], o["체결일"]) for o in st["주문"] if o["전략"] == P.MODEL and o["구분"] == "매도" and o["결과"] == "체결"}
    v = np.array([x[P.MODEL][0] for x in st["잔고"]]) / P.MONEY; print(f"{start} 기본 모델 거래: 백테스트 {len(a)}건, 모의 운용 {len(b)}건, 같은 거래 {len(a & b)}건 | 마지막 잔고 {e[0, -1]:.3f}배, {v[-1]:.3f}배 | 날마다의 수익률 상관 {np.corrcoef(np.diff(np.log(e[0])), np.diff(np.log(v)))[0, 1]:.4f}")
    odd = sorted(a ^ b, key=lambda x: x[2]); stuck = {o["코드"] for o in st["주문"] if o.get("미룸")}; print(f"  다른 거래 {len(odd)}건 중 매도가 밀린 종목 {sum(x[0] in stuck for x in odd)}건, 처음 달라진 거래 {odd[:2]}")
    return a, b


def rules_hold(st):
    """돌파 계좌의 모든 거래가 규칙대로인지, 돈이 맞는지 기록만 보고 다시 따진다."""
    M, D = _G["M"], _G["M"].D; bad = []
    for o in st["주문"]:
        if o["결과"] is None: continue
        t, i, j = D.day(o["결정일"]), D.day(o["체결일"]), M.code[o["코드"]]
        if i != t + 1 + o.get("미룸", 0): bad.append(("체결일", o))
        if o["전략"] == P.BREAK and o["구분"] == "매수":
            up = D.ma250[:, j] + 1.65 * D.sd250[:, j]; c = D.aclose[:, j]
            if not (c[t] > up[t] and c[t - 1] > up[t - 1] and c[t - 2] > up[t - 2] and c[t - 3] <= up[t - 3] and D.kosdaq[t, j] and c[t] / D.ma250[t, j] < 1.27 and D.val20[t, j] / D.mcap[t, j] < .043): bad.append(("매수 조건", o))
        if o["결과"] != "체결": continue
        if o["구분"] == "매수" and o["금액"] > max(P.CAP * D.val20[t, j], D.rawclose[t, j]) * M.px[i, j] / D.rawclose[t, j] * M.adj[i, j] / M.adj[t, j] * 1.02 + 1: bad.append(("매수 한도", o))
        if o["구분"] == "매도" and M.ok[i, j]:                        # 수정주가로 따로 계산한 수익률과 같아야 한다(분할·병합이 낀 거래 포함)
            e = D.day(o["매수일"]); x = M.px * M.adj if "x" not in _G else _G["x"]; _G["x"] = x; want = x[i, j] * (1 - M.slip[i, j]) * (1 - COMMISSION - D.tax[i]) / (x[e, j] * (1 + M.slip[e, j]) * (1 + COMMISSION)) - 1
            _G["split"] = _G.get("split", 0) + (abs(M.adj[i, j] / M.adj[e, j] - 1) > .01)
            if abs(want - o["수익률"]) > 1e-4: bad.append(("수익률", want, o))
        if o["구분"] == "매도" and o["전략"] == P.BREAK and M.ok[i, j]:
            e = D.day(o["매수일"]); x = e + P.HOLD
            while not M.ok[x, j]: x += 1
            if x != i: bad.append(("매도일", o))
    for n in P.PICK:                                                  # 현금 = 시작 자금 - 산 돈 + 판 돈
        c = P.MONEY + sum(o["금액"] * (1 if o["구분"] == "매도" else -1) for o in st["주문"] if o["전략"] == n and o["결과"] == "체결"); last = st["잔고"][-1][n]
        if abs(c - last[1]) > 1: bad.append(("현금", n, c, last))
        if min(x[n][1] for x in st["잔고"]) < 0 or max(x[n][2] for x in st["잔고"]) > P.SLOTS: bad.append(("현금 부족이나 종목 수 초과", n))
    return bad


def perf(v):
    v = np.asarray(v, float); r = np.diff(np.log(v)); return dict(연수익=(np.exp(r.mean() * 245) - 1) * 100, 최대하락=(v / np.maximum.accumulate(v) - 1).min() * 100, 샤프=(np.diff(v) / v[:-1]).mean() / (np.diff(v) / v[:-1]).std() * 245 ** .5)


if __name__ == "__main__":
    pd.set_option("display.width", 200); pd.set_option("display.unicode.east_asian_width", True); starts = sys.argv[1:] or ["2018-12-28", "2021-12-30"]; draws = range(12)
    with ProcessPoolExecutor(3, initializer=init) as ex: R = list(ex.map(replay, [(s, d) for d in draws for s in starts]))
    init()
    for s in starts:
        Z = {d: st for a, d, st in R if a == s}; a, b = same_as_backtest(s, Z[0]); bad = [x for st in Z.values() for x in rules_hold(st)]; print(f"{s} 규칙 위반 {len(bad)}건(계좌 {len(Z)}개, 분할·증자가 낀 거래 {_G.pop('split', 0)}건 포함)", bad[:3])
        q = Z[0]["잔고"]; o = {P.MODEL: perf([x[P.MODEL][0] for x in q])}; W = [perf([x[P.BREAK][0] for x in Z[d]["잔고"]]) for d in draws]; o[P.BREAK + " 평균"] = {k: np.mean([w[k] for w in W]) for k in W[0]}; o[P.BREAK + " 최저"], o[P.BREAK + " 최고"] = min(W, key=lambda w: w["연수익"]), max(W, key=lambda w: w["연수익"])
        for i in ("KOSPI", "KOSDAQ"): o[i] = perf([x[i] for x in q])
        for n in P.PICK: k = P.MODEL if n == P.MODEL else P.BREAK + " 평균"; o[k] |= {"주식비중": np.mean([1 - x[n][1] / x[n][0] for x in q]) * 100, "주당주문": sum(z["전략"] == n and z["결과"] == "체결" for z in Z[0]["주문"]) / len(q) * 5, "못한주문": sum(z["전략"] == n and z["결과"] not in ("체결", None) for z in Z[0]["주문"])}
        print(pd.DataFrame(o).T.round(1).to_string()); D = _G["M"].D; dt = pd.DatetimeIndex([x["날짜"] for x in q])
        d = np.mean([np.diff(np.log([x[P.BREAK][0] for x in Z[k]["잔고"]])) for k in draws], 0); one = np.diff(np.log([x[P.BREAK][0] for x in Z[0]["잔고"]])); m = np.diff(np.log([x[P.MODEL][0] for x in q])); g = pd.Series(one - m, index=dt[1:]).resample("ME").sum(); print(f"두 계좌의 월 수익률 차이: 평균 {g.mean() * 100:.2f}%p, 표준편차 {g.std() * 100:.1f}%p")
