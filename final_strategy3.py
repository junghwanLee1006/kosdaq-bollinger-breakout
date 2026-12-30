"""확정 전략 3차 버전 (2026-12-30, 코스닥 전용)

2차(final_strategy2.py)와 다른 점은 네 가지다.
  파는 때: 40거래일 뒤 시가 -> 더 나은 종목이 나왔을 때 가장 약한 종목과 종가에 바꾼다. 250일선 아래로 내려간 종목은 더 쉽게 바꾼다. 점수가 5거래일 내내 없으면 바로 판다(둘 다 2026-12-30에 추가)
  종목 수: 20 -> 9, 그리고 한 종목을 살 현금을 늘 남겨 둔다(2026-12-29에 '10종목, 현금 없음'에서 변경)
  최소 주가: 500원 -> 1,000원(신호일 종가)
  시가: 3% 넘게 뜨면 사지 않던 규칙을 없앴다(2026-12-30). 종가에 사므로 시가가 사는 값과 이어지지 않고, 빼도 성과가 같다(research/idea_gap.py)

점수: 모델 순위(5·10·20일 예측, 모델 6개 평균)를 0~1로 나타낸 값. 1이 가장 좋다. 보유 종목은 최근 5일 평균을 쓴다.
      모델은 20일 평균 거래대금 3억 원 이상, 종가 1,000원 이상인 종목만 매긴다. 산 뒤에 거래대금이 줄거나 1,000원 아래로 내려가 점수가 없어지면 4일까지는 중간(0.5)으로 두고, 5거래일 내내 없으면 판다.
저녁마다: 점수가 5거래일 내내 없는 보유 종목은 다음 날 종가에 팔기로 한다. 사들인 까닭인 관심이 식었고 팔기도 어려워지기 때문이다. 그 자리는 빈자리로 센다. 그날 거래정지인 종목은 거래가 풀린 뒤에 판단한다.
신호일 저녁: 2차와 같은 매수 신호가 나온 1,000원 이상 종목을 점수가 높은 순으로 세운다. 점수가 0.4보다 낮으면 빈자리가 있어도 사지 않는다(2026-12-30에 추가).
  1) 빈자리가 있으면 위에서부터 빈자리 수만큼 고른다.
  2) 빈자리가 없으면, 남은 신호 종목의 점수가 가장 약한 보유 종목보다 0.2 넘게 높을 때 그 둘을 바꾸기로 한다. 여러 개면 다음 신호 종목과 그다음 약한 종목을 차례로 견준다.
     종가가 250일선 아래로 내려간 보유 종목은 점수에서 0.2를 뺀 값으로 줄을 세우고 견준다. 신호의 점수가 더 높기만 하면 바꾼다는 뜻이다(2026-12-30에 추가).
     산 까닭인 돌파가 실패했는데도, 모델은 떨어진 종목을 좋게 보아 점수를 높게 주기 때문이다(research/weak_points.py).
  거래정지 중인 종목은 점수가 없고 팔 수도 없으므로, 바꿀 대상에서 빼고 빈자리로도 세지 않는다.
다음 날 마감: 팔기로 한 종목과 바꾸기로 한 종목을 팔고, 남겨 둔 현금으로 새 종목을 산다. 둘 다 종가다. 판 돈은 다음 매수에 쓴다.
              현금이 모자라면(하루에 두 번째 교체부터 대개 그렇다) 있는 만큼만 산다.
              정한 금액의 20%도 안 되면 새 종목은 사지 않고 약한 종목만 판다(2026-12-30에 '교체 취소'에서 변경). 빈자리는 다음 신호로 채운다.
              살 종목이 상한가이거나 거래정지면, 또는 팔 종목이 하한가, 거래정지, 무상증자 신주 상장 전이면 교체를 취소하고 저녁에 다시 판단한다.
              마감 동시호가는 매도와 매수가 한꺼번에 체결돼 판 돈으로 살 수 없다. 그래서 현금을 남겨 둔다.
매도: 바꿀 때와 점수가 5거래일 내내 없을 때만 판다. 보유 일수, 손절, 익절 기준은 없다.
비중: 9종목, 살 때 계좌의 10%. 나머지 10%는 현금이다. 산 뒤에는 비중을 다시 맞추지 않는다.

설명서: docs/final3_tech_doc.html
실행: python final_strategy3.py (성과와 거래 목록) | python final_strategy3.py shake (규칙의 숫자를 함께 흔든 계좌 200개). 둘을 동시에 돌리면 약 5분
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import final_strategy2 as V2
from build_cache import CACHE, RESULTS
from engine import COMMISSION, Data, sellable, stats, trade_stats
from final_strategy import SLIP
from final_strategy2 import PERIODS, SEEDS, candidates, spread
from ml_account import ranks

SLOTS, SPARE, LEAST = 9, 1, .2                                      # 종목 수, 현금으로 남기는 자리 수, 정한 금액의 이만큼도 살 현금이 없으면 사지 않는다
SWAP, SMOOTH, FLOOR = .2, 5, 1000                                   # 갈아타는 점수 차이, 보유 종목의 점수를 평균 내는 거래일, 살 수 있는 최소 주가(신호일 종가, 원)
DRY, LOW = 5, .4                                                    # 점수가 이만큼의 거래일 내내 없으면 판다, 점수가 이보다 낮은 신호는 사지 않는다
COLS = ["j", "t_sig", "t_in", "t_out", "px_in", "px_out", "rank", "score", "new", "closed"]
WORKERS = 7                                                         # 두 가지를 동시에 돌려도 되는 만큼
_G = {}


def scores(D, days=SMOOTH, blank=.5):
    """[날짜, 종목] 보유 종목의 점수. 그날 종가까지의 자료로 정해진다. blank: 모델 점수가 없는 종목에 줄 점수. None이면 마지막 점수를 이어 쓴다."""
    R = ranks([np.load(CACHE / f"ml_score_{h}.npy") for h in (5, 10, 20)], np.load(CACHE / "ml_tj.npy"), D.aclose.shape)
    on = np.isfinite(R).any(1)[:, None]                                 # 모델이 있는 날
    R = np.where(on, np.nan_to_num(R if blank is not None else pd.DataFrame(R).ffill().to_numpy(), nan=.5 if blank is None else blank), np.nan)
    return pd.DataFrame(R).rolling(days, min_periods=1).mean().to_numpy(np.float32)


def absent(D):
    """[날짜, 종목] 그날까지 모델 점수가 며칠째 없는지. 모델이 점수를 매기는 종목(ml_tj)이면 0이다."""
    if not hasattr(D, "none"):
        on = np.zeros(D.aclose.shape, bool); on[tuple(np.load(CACHE / "ml_tj.npy", mmap_mode="r").T)] = True; D.none = np.zeros(on.shape, np.int16)
        for t in range(len(on)): D.none[t] = np.where(on[t], 0, D.none[t - 1] + 1)
    return D.none


def last(D, j, t):
    """t일에 산 종목 j의 종가가 끊기기 전 마지막 날. 상장폐지 종목은 그날 종가로 청산한다."""
    if not hasattr(D, "end"):
        ok = np.isfinite(D.aclose); n = ok.sum(0)
        D.end = np.where(n > 0, D.T - 1 - ok[::-1].argmax(0), -1)
        D.hole = n != np.where(n > 0, D.end - ok.argmax(0) + 1, 0)       # 중간에 종가가 끊겼다가 다시 나오는 종목
    if D.hole[j]:
        gap = np.flatnonzero(~np.isfinite(D.aclose[t:, j]))
        return t + int(gap[0]) - 1 if len(gap) else D.T - 1
    return int(D.end[j])


def account(D, S, H, start, end, swap=SWAP, gap=None, slots=SLOTS, slip=SLIP, skip=0., seed=0, warm=0, sell="종가", spare=SPARE, floor=FLOOR, leave=None, early=0., cancel=False, dry=DRY, low=LOW, fail=True, mark=None):
    """계좌 하나의 일별 자산(시작 = 1), 거래, 일별 가장 큰 종목의 비중. S: 매수 신호(candidates), H: 보유 종목의 점수(scores).
    skip: 신호를 무작위로 놓칠 확률. warm: 며칠 먼저 사기 시작할지(final_strategy2.account 참고). 
    sell: "시가"면 다음 날 시가에 먼저 팔고 종가에 산다(비교용). spare: 현금으로 남기는 자리 수. 0이면 판 돈으로 같은 종가에 산다(할 수 없는 체결이라 비교용).
    early: 마감 동시호가 직전에 팔아서 종가보다 불리하게 받는 비율(비교용).
    cancel: 참이면 살 현금이 모자랄 때 약한 종목도 팔지 않는다(2026-12-30 이전의 규칙, 비교용).
    dry: 점수가 이만큼의 거래일 내내 없는 종목을 다음 날 종가에 판다. None이면 팔지 않는다(2026-12-30 이전의 규칙, 비교용).
    low: 점수가 이보다 낮은 신호는 사지 않는다. 0이면 모두 산다(2026-12-30 이전의 규칙, 비교용).
    leave: 다른 매도 규칙을 시험할 때만 쓴다. 저녁마다 leave(D, t, j, 보유 정보)가 참인 종목을 다음 날 종가에 팔고, 그 자리는 빈자리로 센다.
    fail: 참이면 종가가 250일선 아래로 내려간 보유 종목에는 교체 점수 차이를 요구하지 않는다. 거짓이면 다른 종목과 똑같이 본다(2026-12-30 이전의 규칙, 비교용).
    mark: 바꿀 종목을 고르는 규칙을 시험할 때만 쓴다. mark(D, t, j, 보유 정보, 점수)가 돌려주는 점수로 약한 종목을 가린다. nan을 돌려주면 그 종목은 바꾸지 않는다."""
    st, sj, sr = S
    a, b = D.day(start) - warm, D.day(end, "right") - 1
    rng = np.random.default_rng(seed)
    heard = np.flatnonzero((rng.random(len(st)) >= skip) & (D.rawclose[st, sj] >= floor) & ~(sr < low))
    day = np.searchsorted(st[heard], np.arange(a, b + 2))               # 날마다 들은 신호가 heard의 어디부터 어디까지인지
    C, O, N = D.aclose, D.aopen, absent(D) if dry else None
    idx, q, gone = np.empty(0, int), np.empty(0), D.T                   # 보유 종목, 수량, 그 가운데 가장 이른 상장폐지일
    cash, pos, buys, sells, trades = 1., {}, [], {}, []              # sells: 내일 팔 종목 -> (점수, 대신 살 종목)
    eq, top, held, quits = np.empty(b - a + 1), np.empty(b - a + 1), [], []

    def close(j, t, price):
        nonlocal cash
        p, px = pos.pop(j), price * (1 - slip - early) * (1 - COMMISSION - D.tax[t])
        cash += p["q"] * px
        trades.append((j, p["t"] - 1, p["t"], t, p["px"], px, p["rank"], *sells.pop(j, (np.nan, -1)), True))

    for t in range(a, b + 1):
        if sell == "시가":
            for j in [j for j in sells if sellable(D, t, j)]:
                close(j, t, O[t, j])
        have = cash                                                      # 오늘 종가에 판 돈을 쓰기 전의 현금
        for j in quits:                                                  # 점수가 내내 없어(또는 leave로) 팔기로 한 종목. 살 종목이 없어도 판다
            if j in pos and np.isfinite(O[t, j]) and not D.pend[t, j] and D.rawclose[t, j] > D.base[t, j] * (1 - D.lim[t] + .005):
                sells[j] = (H[t - 1, j], -3); close(j, t, C[t, j])
        for j, rank, amt, out in buys:                                   # 마감: 전날 고른 종목을 산다
            if j in pos or not np.isfinite(O[t, j]):                     # 거래정지
                continue
            if gap is not None and (gap(D, t, j) if callable(gap) else O[t, j] > C[t - 1, j] * (1 + gap)):    # 시가가 너무 뜬 종목은 뺀다. 함수를 주면 그날 종가까지 보고 정한다
                continue
            if D.rawclose[t, j] >= D.base[t, j] * (1 + D.lim[t] - .005): # 상한가 마감
                continue
            both, money = sell == "종가" and out in pos, cash
            if both:                                                     # 바꿀 종목을 판 돈까지 쓴다. 못 팔면 교체를 취소한다
                if not np.isfinite(O[t, out]) or D.pend[t, out] or D.rawclose[t, out] <= D.base[t, out] * (1 - D.lim[t] + .005):
                    continue
                money += pos[out]["q"] * C[t, out] * (1 - slip - early) * (1 - COMMISSION - D.tax[t])
            elif len(pos) >= slots:
                continue
            if spare:
                money = min(money, have)
            if money < amt * LEAST:
                if both and not cancel:                                  # 약한 종목만 판다. 판 돈은 내일부터 쓸 수 있고, 빈자리는 저녁에 새 신호로 채운다
                    sells[out] = (sells[out][0], -2)
                    close(out, t, C[t, out])
                continue
            if both:
                close(out, t, C[t, out])
            amt = min(amt, money)
            px = C[t, j] * (1 + slip) * (1 + COMMISSION)
            pos[j] = dict(q=amt / px, px=px, t=t, rank=rank, end=last(D, j, t))
            cash -= amt; have -= amt
        if sell == "종가":                                               # 취소된 교체는 저녁에 다시 판단한다
            sells.clear()
        if len(pos) != len(idx) or list(pos) != held:                    # 보유 종목이 바뀐 날에만 다시 만든다
            held, idx = list(pos), np.fromiter(pos, int, len(pos))
            q, gone = np.array([p["q"] for p in pos.values()]), min((p["end"] for p in pos.values()), default=D.T)
        v = q * C[t, idx]                                                # 저녁: 평가한다
        val = cash + v.sum()
        eq[t - a], top[t - a] = val, v.max(initial=0.) / val
        if gone <= t < D.T - 1:
            for j in [j for j, p in pos.items() if p["end"] <= t]:        # 상장폐지: 마지막 종가로 청산
                close(j, t, C[t, j])
        quits = [j for j, p in pos.items() if (dry and N[t, j] >= dry and np.isfinite(O[t, j])) or (leave and leave(D, t, j, p))]
        i = [k for k in heard[day[t - a]:day[t - a + 1]].tolist() if sj[k] not in pos]
        if not i:
            buys = []
            continue
        live = [j for j, o in zip(idx.tolist(), np.isfinite(O[t, idx])) if j in pos and o]   # 오늘 거래된 보유 종목
        free = max(slots - len(pos) + sum(j in sells or j in quits for j in live), 0)
        i = np.array(i, int)[np.argsort(-sr[i] if not np.isnan(sr[i]).any() else rng.random(len(i)), kind="stable")]
        pick = [(k, None) for k in i[:free]]
        if swap is not None and len(i) > free:                           # 남은 신호 종목과 약한 보유 종목을 차례로 견준다
            h = H[t, live] if mark is None else np.array([mark(D, t, j, pos[j], H[t, j]) for j in live])
            weak = sorted((x, j) for x, j in zip(h - swap * (C[t, live] < D.ma250[t, live]) if fail else h, live) if j not in sells and j not in quits and x == x)
            for k, (h, j) in zip(i[free:], weak):
                if not sr[k] > h + swap:
                    break
                sells[j] = (H[t, j], sj[k])
                pick.append((k, j))
        buys = [(int(sj[k]), sr[k], val / (slots + spare), j) for k, j in pick]
    for j, p in pos.items():
        trades.append((j, p["t"] - 1, p["t"], b, p["px"], C[b, j], p["rank"], H[b, j], -1, False))
    r = pd.DataFrame(trades, columns=COLS)
    return pd.Series(eq[warm:] / eq[warm], D.dates[a + warm:b + 1]), r[r.t_in >= a + warm].reset_index(drop=True), top[warm:]


def init(S, tag, kinds):
    import warnings
    warnings.filterwarnings("ignore")
    _G.update(D=Data(), S=S, H={d: np.load(CACHE / f"final3_{tag}_{d}.npy", mmap_mode="r") for d in kinds})


def row(name, per, e, r, top=None):
    y, t = e.resample("YE").last(), trade_stats(r.px_out / r.px_in - 1, r.t_out - r.t_in + 1)
    s = dict(설정=name, 기간=per, **stats(e), 거래=t["n"], 주당매수=t["n"] / len(e) * 5, 보유일=(r.t_out - r.t_in).mean(), 승률=t["win"], 평균=t["avg"], 손익비=t["PF"], 최대비중=np.nan if top is None else np.quantile(top, .95) * 100)
    return s | {i.year: v for i, v in ((y / y.shift(1).fillna(1.) - 1) * 100).items()}


def job(a):
    name, per, seeds, skip, kw = a
    out, D = [], _G["D"]
    for k in seeds:
        c = dict(skip=skip, seed=k, warm=spread(k))
        if name.startswith("2차"):
            out.append(row(name, per, *V2.account(D, _G["S"], *PERIODS[per], **c, **kw)))
        else:
            q = dict(kw); out.append(row(name, per, *account(D, _G["S"], _G["H"][q.pop("score", SMOOTH)], *PERIODS[per], **c, **q)))
    return out


def trade_list(D, S, H):
    """신호를 하나도 놓치지 않은 계좌의 실제 거래."""
    r = account(D, S, H, *PERIODS["전체"])[1]
    d = lambda x: D.dates[x].strftime("%Y-%m-%d")
    c = r.closed.astype(bool)
    return pd.DataFrame({"종목코드": D.tickers[r.j], "종목명": D.names[r.j], "신호일": d(r.t_sig), "매수일": d(r.t_in), "매도일": np.where(c, d(r.t_out), "보유중"), "보유거래일": r.t_out - r.t_in,
                         "매수가": D.rawclose[r.t_in, r.j], "수익률%": ((r.px_out / r.px_in - 1) * 100).round(2), "살 때 점수": (r["rank"] * 100).round(1), "팔 때 점수": (r.score * 100).astype(float).round(1),
                         "판 까닭": np.select([~c, r.new >= 0, r.new == -2, r.new == -3], ["", "교체", "현금이 모자라 팔기만", "점수 없음"], "상장폐지"), "바꿔 산 종목": np.where(r.new >= 0, D.names[r.new], "")}).sort_values(["신호일", "종목코드"])


def main():
    D = Data(); S = candidates(D); kinds = {1: (1, .5), 3: (3, .5), 5: (5, .5), 10: (10, .5), "0점": (5, 0.), "마지막": (5, None)}
    for n, x in kinds.items(): np.save(CACHE / f"final3_main_{n}.npy", scores(D, *x))
    H = np.load(CACHE / f"final3_main_{SMOOTH}.npy")
    near = {"점수 차이 0": dict(swap=0), "점수 차이 0.1": dict(swap=.1), "점수 차이 0.3": dict(swap=.3), "점수 하루치": dict(score=1), "점수 3일 평균": dict(score=3), "점수 10일 평균": dict(score=10), "점수 없는 종목은 0점": dict(score="0점"), "점수가 없으면 마지막 점수": dict(score="마지막"), "시가가 3% 넘게 뜨면 제외": dict(gap=V2.GAP),
            "5종목": dict(slots=5), "15종목": dict(slots=15), "20종목": dict(slots=20), "30종목": dict(slots=30), "슬리피지 0.5%": dict(slip=.005), "시가 매도": dict(sell="시가", slots=10, spare=0), "10종목, 현금 없음": dict(slots=10, spare=0), "현금이 모자라면 교체 취소": dict(cancel=True), "점수가 없어도 팔지 않음": dict(dry=None), "점수 없는 날 3일": dict(dry=3), "점수 없는 날 10일": dict(dry=10), "250일선 아래도 똑같이 봄": dict(fail=False), "최소 점수 없음": dict(low=0.), "최소 점수 30점": dict(low=.3), "최소 점수 50점": dict(low=.5), "최소 주가 500원": dict(floor=500), "최소 주가 2,000원": dict(floor=2000)}
    J = [(n, p, range(s, s + 10), .3, {}) for n in ("2차", "3차") for p in PERIODS for s in range(0, SEEDS, 10)]
    J += [(n, p, range(s, s + 10), .3, kw) for n, kw in near.items() for p in ("2013-18", "2019-26", "2022-26") for s in range(0, SEEDS, 10)]
    J += [("3차, 신호를 놓치지 않은 계좌", p, [0], 0., {}) for p in PERIODS]
    J.sort(key=lambda a: a[1] != "전체")                                 # 오래 걸리는 것부터
    with ProcessPoolExecutor(WORKERS, initializer=init, initargs=(S, "main", list(kinds))) as ex:
        r = pd.DataFrame([x for o in ex.map(job, J) for x in o])
    r = r.rename(columns=dict(CAGR="연수익", MDD="최대하락", Vol="변동성", Sharpe="샤프"))
    g = r.groupby(["설정", "기간"], sort=False)
    t = g[["연수익", "최대하락", "변동성", "샤프", "거래", "주당매수", "보유일", "승률", "평균", "손익비", "최대비중"]].mean().assign(하위10=g.연수익.quantile(.1), 상위10=g.연수익.quantile(.9), 계좌수=g.size())
    t = t.reindex([(n, p) for n in ["2차", "3차", "3차, 신호를 놓치지 않은 계좌", *near] for p in PERIODS if (n, p) in t.index])
    t.round(3).to_csv(RESULTS / "results_final3.csv", encoding="utf-8-sig"); print(t.round(2).to_string())
    y = r[r.기간 == "전체"].groupby("설정")[[c for c in r.columns if isinstance(c, int)]].mean().T[["2차", "3차"]]
    for m in ("KOSDAQ", "KOSPI"):
        x = D.index[m].resample("YE").last(); x = (x / x.shift(1) - 1) * 100; x.index = x.index.year; y[m] = x
    y.index.name = "연도"; y.round(2).to_csv(RESULTS / "results_final3_years.csv", encoding="utf-8-sig"); print(y.round(1).to_string())
    l = trade_list(D, S, H); l.to_csv(RESULTS / "final3_trades.csv", index=False, encoding="utf-8-sig"); print("거래 목록", len(l), "건, 보유중", (l.매도일 == "보유중").sum())


def shake_job(k):
    """규칙의 숫자를 함께 조금씩 흔든 계좌 하나. 사는 조건은 2차와 3차에 똑같이 쓴다."""
    import final2_doc_data as M
    D = _G["D"]; g = np.random.default_rng(10 ** 5 + k)
    if "R" not in M._G: M._G["R"] = np.load(CACHE / "final3_shake_rank.npy", mmap_mode="r")
    S = M.picks(D, k=g.uniform(1.5, 1.8), gap=g.uniform(.24, .30), turn=g.uniform(.038, .048)); h = int(g.integers(35, 46)); gp, c = g.uniform(.02, .05), dict(skip=.3, seed=k, warm=spread(k, h)); sw, d, dr, lo = g.uniform(.1, .3), int(g.choice([3, 5, 10])), int(g.integers(3, 8)), g.uniform(.3, .5); o = []
    for p in PERIODS:
        for n, kw in {"2차": {}, "2차, 10종목": dict(slots=10)}.items():
            o.append(row(n, p, *V2.account(D, S, *PERIODS[p], hold=h, gap=gp, **kw, **c)) | dict(계좌=k))
        for n, kw in {"3차": {}, "3차, 시가 매도": dict(sell="시가", slots=10, spare=0), "3차, 20종목": dict(slots=20)}.items():
            o.append(row(n, p, *account(D, S, _G["H"][d], *PERIODS[p], swap=sw, dry=dr, low=lo, **kw, **c)) | dict(계좌=k))
    return o


def shake():
    """정한 숫자가 우연히 잘 맞은 것인지 보려고 숫자를 가까운 값으로 흔든다. 시가 갭은 2차에만 쓴다. 점수 차이 0.1~0.3, 점수 평균 3·5·10일, 점수 없는 날 3~7일, 최소 점수 30~50점, 2차의 보유 35~45일."""
    D = Data(); np.save(CACHE / "final3_shake_rank.npy", ranks([np.load(CACHE / f"ml_score_{h}.npy") for h in (5, 10, 20)], np.load(CACHE / "ml_tj.npy"), D.aclose.shape))
    for n in (3, 5, 10): np.save(CACHE / f"final3_shake_{n}.npy", scores(D, n))
    with ProcessPoolExecutor(WORKERS, initializer=init, initargs=(candidates(D), "shake", (3, 5, 10))) as ex:
        r = pd.DataFrame([x for o in ex.map(shake_job, range(SEEDS)) for x in o]).rename(columns=dict(CAGR="연수익", MDD="최대하락", Sharpe="샤프"))
    w = r.pivot_table(index="계좌", columns=["설정", "기간"], values="연수익"); t = r.groupby(["설정", "기간"], sort=False)[["연수익", "최대하락", "샤프", "주당매수", "보유일", "최대비중"]].mean(); t["하위10"], t["상위10"] = (r.groupby(["설정", "기간"], sort=False).연수익.quantile(x) for x in (.1, .9)); t = t.reindex([(n, p) for n in dict.fromkeys(r.설정) for p in PERIODS])
    t["2차보다 나은 비율"] = [float((w[k] > w["2차", k[1]]).mean() * 100) for k in t.index]; t.round(3).to_csv(RESULTS / "results_final3_shake.csv", encoding="utf-8-sig"); print(t.round(1).to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
    shake() if sys.argv[1:] == ["shake"] else main()
