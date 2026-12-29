"""확정 전략 2차 버전 (2026-12-29, 코스닥 전용)

같은 날 3차 버전(final_strategy3.py)으로 바뀌었다. 3차도 매수 신호와 비교 기준을 이 파일에서 가져다 쓴다.

신호일 저녁: 확정 전략(final_strategy.py)과 같은 조건을 종가에 모두 충족한 종목이 후보다.
  1) 종가가 250일 이동평균 + 1.65σ 를 상향 돌파 (전일 종가는 상단 이하)
  2) 종가가 250일선보다 27% 넘게 높지 않음
  3) 20일 평균 거래대금 / 시가총액 < 4.3%
  대상: 보통주, 스팩 제외, 최근 20일 거래정지 없음, 20일 평균 거래대금 3억 원 이상, 주가 500원 이상
  후보를 모델 순위(5·10·20일 예측, 모델 6개 평균)가 높은 순으로 빈자리 수만큼 고른다. 다음 날 아침에 팔 자리도 빈자리로 센다.
다음 날 아침: 시가가 신호일 종가보다 3% 넘게 높으면 그 종목은 사지 않는다. 그 자리는 다른 후보로 채우지 않고 다음 신호를 기다린다.
다음 날 종가: 남은 종목을 산다. 상한가로 마감하는 종목은 살 수 없다.
매도: 매수일 포함 40거래일 보유 후 다음 날 시가
비중: 20종목 동일비중(5%)

1차와 달라진 것은 세 가지다: 사는 순서(무작위 -> 모델 순위), 갭 제외(없음 -> 3%), 사는 때(다음 날 시가 -> 다음 날 종가).
모델 순위가 2013년부터 있어 백테스트도 2013년부터다. 종가 1,000원 미만 종목은 모델 순위가 없어 중간(0.5)으로 둔다.
실행: python final_strategy2.py (cache/ml_score_5·10·20.npy 필요, short_ml.py가 만든다)
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE, RESULTS
from engine import COMMISSION, Data, buyable, sellable, stats, trade_stats
from final_strategy import HOLD, SLIP, SLOTS, signal
from ml_account import ranks

GAP = .03
SEEDS = 200                                                         # 계좌 100개로는 평균이 1%p쯤 흔들린다
PERIODS = {"2013-18": ("2013-01-10", "2018-12-31"), "2019-26": ("2019-01-02", "2026-12-07"), "2022-26": ("2022-01-03", "2026-12-07"), "전체": ("2013-01-10", "2026-12-07")}
V1 = dict(ranked=False, gap=None, entry="시가")                       # 1차 버전(final_strategy.py)
_D = _S = None


def candidates(D):
    """신호일, 종목, 모델 순위(1 = 가장 좋음). 모두 신호일 종가까지의 자료로 정해진다. 모델이 아직 없던 2012년까지는 빈 값이고, 그때는 무작위로 고른다."""
    R = ranks([np.load(CACHE / f"ml_score_{h}.npy") for h in (5, 10, 20)], np.load(CACHE / "ml_tj.npy"), D.aclose.shape)
    t, j = np.nonzero(signal(D))
    return t, j, np.where(np.isfinite(R).any(1)[t], np.nan_to_num(R[t, j], nan=.5), np.nan)


def account(D, S, start, end, ranked=True, gap=GAP, entry="종가", hold=HOLD, slots=SLOTS, slip=SLIP, skip=0., seed=0, leave=None, warm=0):
    """계좌 하나의 일별 자산(시작 = 1)과 거래. skip: 신호를 무작위로 놓칠 확률(놓치는 신호에 따라 결과가 얼마나 갈리는지 본다).
    warm: 며칠 먼저 사기 시작할지. 자리는 며칠 만에 다 차고 그 뒤로 40일마다 한꺼번에 바뀌므로, 모든 계좌가 같은 날 시작하면 그 날짜의 운이 평균에 남는다. 반환은 start부터다.
    leave: 다른 매도 규칙을 시험할 때만 쓴다. 저녁마다 leave(D, t, j, 보유 정보)가 참이면 다음 날 시가에 판다."""
    st, sj, sr = S
    a, b = D.day(start) - warm, D.day(end, "right") - 1
    rng = np.random.default_rng(seed)
    heard = rng.random(len(st)) >= skip
    C, O = D.aclose, D.aopen
    P = O if entry == "시가" else C
    cash, pos, buys, sells, trades, eq = 1., {}, [], set(), [], np.empty(b - a + 1)

    def close(j, t, price):
        nonlocal cash
        p, px = pos.pop(j), price * (1 - slip) * (1 - COMMISSION - D.tax[t])
        cash += p["q"] * px
        sells.discard(j)
        trades.append((j, p["sig"], p["t"], t, p["px"], px, p["rank"], True))

    for t in range(a, b + 1):
        for j in [j for j in sells if sellable(D, t, j)]:                # 아침: 40일이 지난 종목을 시가에 판다
            close(j, t, O[t, j])
        for j, rank, amt in buys:                                        # 전날 고른 종목을 산다
            if len(pos) >= slots or cash < amt * .2:
                break
            if j in pos or not np.isfinite(O[t, j]):                     # 거래정지
                continue
            if gap is not None and O[t, j] > C[t - 1, j] * (1 + gap):    # 시가가 너무 뜬 종목은 뺀다
                continue
            if not buyable(D, t, j) if entry == "시가" else D.rawclose[t, j] >= D.base[t, j] * (1 + D.lim[t] - .005):
                continue
            amt = min(amt, cash)
            px = P[t, j] * (1 + slip) * (1 + COMMISSION)
            pos[j] = dict(q=amt / px, px=px, t=t, sig=t - 1, rank=rank)
            cash -= amt
        val = cash
        for j, p in list(pos.items()):                                   # 저녁: 평가하고, 40일째면 내일 팔 목록에 넣는다
            val += p["q"] * C[t, j]
            if t < D.T - 1 and not np.isfinite(C[t + 1, j]):             # 상장폐지: 마지막 종가로 청산
                close(j, t, C[t, j])
            elif t - p["t"] + 1 >= hold or (leave and leave(D, t, j, p)):
                sells.add(j)
        eq[t - a] = val
        free = slots - len(pos) + len(sells)
        i = np.arange(*np.searchsorted(st, [t, t + 1]))
        i = i[heard[i]]
        i = i[[j not in pos for j in sj[i]]] if len(i) else i
        i = i[np.argsort(-sr[i] if ranked and not np.isnan(sr[i]).any() else rng.random(len(i)), kind="stable")][:max(free, 0)]
        buys = [(sj[k], sr[k], val / slots) for k in i]
    for j, p in pos.items():
        trades.append((j, p["sig"], p["t"], b, p["px"], C[b, j], p["rank"], False))
    r = pd.DataFrame(trades, columns=["j", "t_sig", "t_in", "t_out", "px_in", "px_out", "rank", "closed"])
    return pd.Series(eq[warm:] / eq[warm], D.dates[a + warm:b + 1]), r[r.t_in >= a + warm].reset_index(drop=True)


def init(S):
    global _D, _S
    _D, _S = Data(), S


def spread(k, hold=HOLD):
    """k번째 계좌가 며칠 먼저 시작하는지. 계좌 SEEDS개의 시작일을 보유 기간 전체에 고르게 흩는다."""
    return k * hold // SEEDS


def job(a):
    name, per, seeds, skip, kw = a
    out = []
    for k in seeds:
        e, r = account(_D, _S, *PERIODS[per], skip=skip, seed=k, warm=spread(k, kw.get("hold", HOLD)), **kw)
        y = e.resample("YE").last()
        t = trade_stats(r.px_out / r.px_in - 1, r.t_out - r.t_in + 1)
        out.append(dict(설정=name, 기간=per, **stats(e), 거래=t["n"], 승률=t["win"], 평균=t["avg"], 손익비=t["PF"]) | {i.year: v for i, v in ((y / y.shift(1).fillna(1.) - 1) * 100).items()})
    return out


def trade_list(D, S):
    """신호를 하나도 놓치지 않은 계좌의 실제 거래."""
    r = account(D, S, *PERIODS["전체"])[1]
    d = lambda x: D.dates[x].strftime("%Y-%m-%d")
    return pd.DataFrame({"종목코드": D.tickers[r.j], "종목명": D.names[r.j], "신호일": d(r.t_sig), "매수일": d(r.t_in), "매도일": np.where(r.closed.astype(bool), d(r.t_out), "보유중"),
                         "신호일종가": D.rawclose[r.t_sig, r.j], "매수가": D.rawclose[r.t_in, r.j], "수익률%": ((r.px_out / r.px_in - 1) * 100).round(2), "모델순위%": (r["rank"] * 100).round(1),
                         "시가갭%": ((D.aopen[r.t_in, r.j] / D.aclose[r.t_sig, r.j] - 1) * 100).round(2)}).sort_values(["신호일", "종목코드"])


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True)
    D = Data(); S = candidates(D)
    main = {"1차 (무작위 순서, 시가 매수)": V1, "1차 + 모델 순위순": V1 | dict(ranked=True), "2차": {}}
    near = {"갭 제외 없음": dict(gap=None), "갭 2%": dict(gap=.02), "갭 5%": dict(gap=.05), "보유 30일": dict(hold=30), "보유 50일": dict(hold=50), "10종목": dict(slots=10), "30종목": dict(slots=30), "슬리피지 0.5%": dict(slip=.005)}
    J = [(n, p, range(s, s + 10), .3, kw) for n, kw in main.items() for p in PERIODS for s in range(0, SEEDS, 10)]
    J += [(n, p, range(s, s + 10), .3, kw) for n, kw in near.items() for p in ("2013-18", "2019-26", "2022-26") for s in range(0, SEEDS, 10)]
    J += [("2차, 신호를 놓치지 않은 계좌", p, [0], 0., {}) for p in PERIODS]
    J.sort(key=lambda a: a[1] != "전체")                                 # 오래 걸리는 것부터
    with ProcessPoolExecutor(12, initializer=init, initargs=(S,)) as ex:
        r = pd.DataFrame([x for o in ex.map(job, J) for x in o])
    r = r.rename(columns=dict(CAGR="연수익", MDD="최대하락", Vol="변동성", Sharpe="샤프"))
    g = r.groupby(["설정", "기간"], sort=False)
    t = g[["연수익", "최대하락", "변동성", "샤프", "거래", "승률", "평균", "손익비"]].mean().assign(하위10=g.연수익.quantile(.1), 상위10=g.연수익.quantile(.9), 계좌수=g.size())
    t = t.reindex([(n, p) for n in [*main, "2차, 신호를 놓치지 않은 계좌", *near] for p in PERIODS if (n, p) in t.index])
    t.round(3).to_csv(RESULTS / "results_final2.csv", encoding="utf-8-sig"); print(t.round(2).to_string())
    y = r[r.기간 == "전체"].groupby("설정")[[c for c in r.columns if isinstance(c, int)]].mean().T[[*main]]
    for m in ("KOSDAQ", "KOSPI"):
        x = D.index[m].resample("YE").last(); x = (x / x.shift(1) - 1) * 100; x.index = x.index.year; y[m] = x
    y.index.name = "연도"; y.round(2).to_csv(RESULTS / "results_final2_years.csv", encoding="utf-8-sig"); print(y.round(1).to_string())
    print("지수", {p: {m: {k: round(float(v), 1) for k, v in stats(D.index[m].loc[P[0]:P[1]]).items()} for m in ("KOSDAQ", "KOSPI")} for p, P in PERIODS.items()})
    l = trade_list(D, S); l.to_csv(RESULTS / "final2_trades.csv", index=False, encoding="utf-8-sig"); print("거래 목록", len(l), "건, 보유중", (l.매도일 == "보유중").sum())
