"""상세 설명서(final3_tech_doc.html)에 넣을 값을 만들어 cache/final3_tech_doc.json에 저장한다.

STEPS는 문서에 그대로 실리는 단계별 확인 코드다. 위에서부터 차례로 실행하고 화면에 나온 글자까지 저장하므로, 문서의 코드와 결과가 어긋날 수 없다.
실행: python docs/final3_tech_doc_data.py steps (확인 코드만 돌려 결과를 보여 준다. 약 15초) | python docs/final3_tech_doc_data.py (문서에 쓸 값까지 모두 만든다. 약 2분 30초)"""
import _root
import contextlib
import io
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from build_cache import CACHE

STEPS = {}
STEPS["준비"] = '''import numpy as np, pandas as pd
from short_lib import Short

S = Short(); D = S.D                              # [날짜, 종목] 표: 수정주가, 거래대금, 시가총액 등
load = lambda name: np.load(f"cache/ml_{name}.npy", mmap_mode="r")
number = {code: i for i, code in enumerate(D.tickers)}
t, j = D.day("2026-04-15"), number["311320"]      # 신호일, 지오엘리먼트

print("거래일 × 종목:", D.aclose.shape)
print("기간:", D.dates[0].date(), "~", D.dates[-1].date())
print(D.names[j], "종가", int(D.rawclose[t, j]), "수정종가", int(D.aclose[t, j]))'''

STEPS["수정주가"] = '''k, b = number["035720"], D.day("2021-04-15")       # 카카오가 1주를 5주로 나눈 날
a = np.flatnonzero(np.isfinite(D.rawclose[:b, k]))[-1]
f = D.base[b, k] / D.rawclose[a, k]               # 조정계수 = 기준가 ÷ 직전 종가

print("직전 종가", int(D.rawclose[a, k]), " 기준가", int(D.base[b, k]), " 조정계수", round(f, 6))
print("분할 전날 수정종가 ÷ 종가:", round(D.aclose[a, k] / D.rawclose[a, k], 6))
print("분할한 날 수정종가 ÷ 종가:", round(D.aclose[b, k] / D.rawclose[b, k], 6))'''

STEPS["대상"] = '''U = D.universe(min_value=3e8, min_price=1000) & S.trade
u = np.flatnonzero(U[t])                          # 신호일의 대상 종목

print("대상 종목", len(u), " 그중 코스닥", int(D.kosdaq[t, u].sum()))
print("마지막 날(2026-12-07) 대상 종목", int(U[-1].sum()))
print("20일 평균 거래대금", round(D.val20[t, j] / 1e8, 2), "억원")'''

STEPS["팩터"] = '''def factors(t):
    """t일 종가까지의 250거래일로 팩터 37개를 구한다. 코스닥 여부는 뒤에서 붙인다."""
    w = slice(t - 249, t + 1); C, O, H, L, V = (x[w] for x in (S.C, S.O, S.H, S.L, D.value))
    mean = lambda x, n: np.nanmean(x[-n:], 0)
    std = lambda x, n: np.nanstd(x[-n:], 0, ddof=1)               # 표본표준편차(n-1)
    top = lambda x, n: np.nanmax(x[-n:], 0)
    P = np.vstack([np.full(C.shape[1], np.nan), C[:-1]])          # 전일 종가
    r, on, day = (C / P - 1).round(10), (O / P - 1).round(10), (C / O - 1).round(10)
    pos = np.where(H > L, (C - L) / (H - L), 0.5).round(10)
    val, mcap, sd20, sd60 = mean(V, 20), D.mcap[t], std(r, 20), std(r, 60)
    now, r5 = C[-1], C[-1] / C[-6] - 1

    F = {f"r{n}": now / C[-1 - n] - 1 for n in (1, 2, 3, 5, 10, 20, 60, 120, 249)}
    F |= {"on1": on[-1], "day1": day[-1], "on5": 5 * mean(on, 5), "day5": 5 * mean(day, 5),
          "on20": 20 * mean(on, 20), "day20": 20 * mean(day, 20)}
    F |= {"pos1": pos[-1], "pos5": mean(pos, 5),
          "hi20": now / top(H, 20) - 1, "hi250": now / top(C, 250) - 1,
          "z20": (now - mean(C, 20)) / std(C, 20), "z250": (now - C.mean(0)) / C.std(0),
          "rz1": r[-1] / sd60, "rz5": r5 / sd60}                  # z250만 모표준편차(n)
    F |= {"sd20": sd20, "sd60": sd60, "sdr": sd20 / sd60, "max20": top(r, 20), "min20": -top(-r, 20),
          "hl20": mean(H / L - 1, 20)}
    F |= {"vr1": V[-1] / val, "vr5": mean(V, 5) / mean(V, 60), "turn": val / mcap, "val": val,
          "illiq": mean(np.abs(r) / (np.where(V > 0, V, np.nan) / 1e10), 20),
          "upv": mean(np.where(r > 0, V, 0), 20) / val}
    F |= {"mcap": mcap, "price": D.rawclose[t]}
    return pd.DataFrame(F).round(10)

F = factors(t)
v = F.loc[j] / F.columns.isin(["val", "mcap"]).choose([1, 1e8])      # 거래대금과 시가총액은 억원
v = [f"{k:<6}{x:>11,.4f}" for k, x in v.items()]
for i in range(0, len(v), 4): print("    ".join(v[i:i + 4]))'''

STEPS["순위"] = '''R = F.loc[u].rank(pct=True)                       # 그날 대상 종목 안에서의 순위(0~1)
R["kosdaq"] = D.kosdaq[t, u].astype(float)        # 코스닥이면 1. 순위로 바꾸지 않는다

names = pd.read_csv("cache/ml_names.csv").iloc[:, 0].tolist()
rows = np.flatnonzero(load("tj")[:, 0] == t)      # 저장된 학습 자료에서 같은 날의 행
gap = np.abs(R[names].to_numpy() - load("X")[rows])

print("저장된 입력 표", load("X").shape)
print("이날 비교한 값", gap.size, "개, 최대 차이", f"{gap.max():.7f}")
print(R.loc[j, ["val", "turn", "sd60", "r20", "z250", "illiq"]].round(3).to_string())'''

STEPS["정답"] = '''for h in (5, 10, 20):
    buy, sell = S.O[t + 1, u], S.so[t + 1 + h, u]  # so: 그날 팔 수 없으면 팔 수 있는 첫날의 시가
    ret = np.where(S.can_open[t + 1, u], sell / buy - 1, np.nan)
    rank = pd.Series(ret, index=u).rank(pct=True)
    same = np.nanmax(np.abs(ret - load(f"ret_{h}")[rows]))
    print(f"{h:>2}일  수익률 {ret[list(u).index(j)]:+.2%}  순위 {rank[j]:.3f}",
          f" 정답 {rank[j] - 0.5:+.3f}  (저장된 수익률과 최대 차이 {same:.7f})")'''

STEPS["학습"] = '''from sklearn.ensemble import HistGradientBoostingRegressor

def train(year, h, s):
    """year년을 채점할 h일 모델을 표본 번호 s로 학습한다."""
    # X: 입력, day: 행마다의 날짜, first: 해마다의 첫 거래일, sold: 실제로 판 날
    X, day, first = load("X"), load("tj")[:, 0], load("ybeg")
    ret, sold, cut = load(f"ret_{h}"), load(f"end_{h}"), first[year - 2011]

    # 1. 쓸 수 있는 행: 2011년부터, 첫 거래일보다 h+3일 이상 앞섰고, 그해가 되기 전에 판 신호
    i = np.flatnonzero((day >= first[0]) & (day < cut - h - 2) & np.isfinite(ret) & (sold < cut))
    # 2. 정답: 같은 날 종목끼리의 수익률 순위 - 0.5
    z = pd.Series(ret[i]).groupby(day[i]).rank(pct=True).to_numpy(np.float32) - 0.5
    # 3. 30만 행을 뽑아 원래 순서로 정렬
    k = np.sort(np.random.default_rng(year + 1000 * s).choice(len(i), 300_000, replace=False))
    # 4. 학습
    model = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=1000,
        l2_regularization=10.0, random_state=0).fit(X[i[k]], z[k])
    # 5. 그해 전체를 채점
    w = (day >= cut) & (day < first[year - 2010])
    return model, len(i), w, model.predict(X[w]).astype(np.float32)

model, n, w, pred = train(2026, 20, 1)
print(f"학습 후보 {n:,}행, 나무 {model.n_iter_}그루, 채점 {len(pred):,}행")
print("저장된 예측과의 최대 차이:", np.abs(pred - load("score_20001")[w]).max())'''

STEPS["점수"] = '''def day_score(d, show=None):
    """d일 대상 종목의 점수(0~100). show에 종목 번호를 주면 중간 값을 보여 준다."""
    rows = np.flatnonzero(load("tj")[:, 0] == d); stock, total = load("tj")[rows, 1], 0
    for h in (5, 10, 20):
        six = np.array([load(f"score_{h}{s:03d}")[rows] for s in range(1, 7)])  # 모델 6개의 예측
        rank = pd.Series(six.mean(0), index=stock).rank(pct=True).astype(np.float32)
        total = total + rank
        if show is not None:
            m = list(stock).index(show)
            print(f"{h:>2}일  예측", *(f"{x:.3f}" for x in six[:, m]),
                  f" 평균 {six[:, m].mean():.4f}  순위 {rank[show]:.4f}")
    if show is not None:
        place = int((total > total[show]).sum()) + 1
        print(f"순위의 합 {total[show]:.4f}, {len(total)}종목 중 {place}위")
    return total.rank(pct=True) * 100

score = day_score(t, show=j)
print("점수", round(score[j], 1))'''

STEPS["신호"] = '''C = D.aclose
avg, sigma = C[t - 249:t + 1, j].mean(), C[t - 249:t + 1, j].std()     # 모표준편차
print(f"250일 평균 {avg:,.1f}  표준편차 {sigma:.1f}  상단선 {avg + 1.65 * sigma:,.1f}")

upper = D.ma250 + 1.65 * D.sd250
sig = U[t] & D.kosdaq[t] & (C[t] > upper[t]) & (C[t - 1] <= upper[t - 1])
sig &= (C[t] / D.ma250[t] - 1 < 0.27) & (D.val20[t] / D.mcap[t] < 0.043)

new = score[np.flatnonzero(sig)].sort_values(ascending=False)          # 점수가 높은 순
for i, v in new.items():
    print(f"{v:5.1f}  {D.names[i]}")'''

STEPS["교체"] = '''# 신호를 하나도 놓치지 않은 계좌의 거래 목록
T = pd.read_csv("results/final3_trades.csv", dtype={"종목코드": str})
own = T[(T.매수일 <= "2026-04-15") & ~(T.매도일 <= "2026-04-15")].종목코드.map(number)

five = pd.DataFrame({d: day_score(d) for d in range(t - 4, t + 1)})    # 최근 5거래일의 점수
hold = five.reindex(own).fillna(50).mean(axis=1).sort_values()         # 점수가 없는 날은 50점
out = five.reindex(own).isna().all(axis=1)                             # 5거래일 내내 점수가 없으면 판다
held = [f"{D.names[i]} {v:.1f}" for i, v in hold.items()]
print(f"보유 {len(own)}종목 ", ", ".join(held[:5])); print(" " * 11, ", ".join(held[5:]))
print(f"점수가 없어 팔 종목 {out.sum()}개, 40점보다 낮아 뺀 신호 {(new < 40).sum()}개")

for (a, x), (b, y) in zip(new[new >= 40].drop(own, errors="ignore").items(), hold.items()):
    swap = x > y + 20
    print(f"{D.names[a]} {x:.1f} - {D.names[b]} {y:.1f} = {x - y:.1f} ->", "교체" if swap else "중단")
    if not swap: break'''

STEPS["체결"] = '''b, e = D.day("2026-04-16"), D.day("2026-05-15")                       # 산 날, 판 날
gap = D.aopen[b, j] / C[t, j] - 1                                    # 3%보다 크면 사지 않는다
buy = C[b, j] * (1 + 0.002) * (1 + 0.00015)                          # 슬리피지, 수수료
sell = C[e, j] * (1 - 0.002) * (1 - 0.00015 - D.tax[e])              # 슬리피지, 수수료, 거래세
row = T[(T.종목코드 == "311320") & (T.매수일 == "2026-04-16")].iloc[0]

print(f"시가 갭 {gap:.1%}, 보유 {e - b}거래일, 거래세 {D.tax[e]:.2%}")
print(f"매수 {C[b, j]:,.0f} -> 단가 {buy:,.1f},  매도 {C[e, j]:,.0f} -> 단가 {sell:,.1f}")
print(f"수익률 {sell / buy - 1:+.2%}  (거래 목록에 적힌 값 {row['수익률%']:+.2f}%)")'''


def run(show=False):
    """확인 코드를 차례로 돌리고 (변수, 단계별 출력)을 돌려준다."""
    ns, out = {}, {}
    for k, code in STEPS.items():
        f = io.StringIO()
        with contextlib.redirect_stdout(f), warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore"); exec(compile(code, f"<{k}>", "exec"), ns)
        out[k] = f.getvalue().rstrip()
        if show: print(f"\n[{k}]\n{out[k]}", flush=True)
    return ns, out


def refit(a):
    """문서에 실린 학습 코드로 모델 하나를 다시 학습해 저장된 예측과 비교한다."""
    y, h = a; ns = dict(np=np, pd=pd, load=lambda k: np.load(CACHE / f"ml_{k}.npy", mmap_mode="r")); exec(STEPS["학습"].split("\nmodel, n, w, pred")[0], ns)
    M, n, w, p = ns["train"](y, h, 1); v = -M.validation_score_
    return dict(해=y, h=h, 후보=n, 나무=int(M.n_iter_), 줄인오차=float(1 - v[-1] / v[0]) * 100, 차이=float(np.abs(p - ns["load"](f"score_{h}001")[w]).max()))


def single_ic():
    """팩터 하나와 이후 20거래일 수익률의 순위 상관을 날마다 재서 {팩터: (2013~21년 평균, 2022년 이후 평균)}으로 돌려준다."""
    from concurrent.futures import ThreadPoolExecutor
    X = np.load(CACHE / "ml_X.npy", mmap_mode="r"); t = np.load(CACHE / "ml_tj.npy")[:, 0]; yb = np.load(CACHE / "ml_ybeg.npy"); a = np.searchsorted(t, yb[2]); t = t[a:]
    y = pd.Series(np.load(CACHE / "ml_ret_20.npy")[a:]).groupby(t).rank(pct=True).to_numpy(np.float64); st = np.flatnonzero(np.r_[True, t[1:] != t[:-1]]); new = t[st] >= yb[2022 - 2011]

    def one(c):
        x = np.asarray(X[a:, c], np.float64); k = np.isfinite(x) & np.isfinite(y); S = lambda v: np.add.reduceat(np.where(k, v, 0.), st); m, sx, sy = S(np.ones(len(x))), S(x), S(y)
        with np.errstate(all="ignore"): r = (S(x * y) - sx * sy / m) / np.sqrt((S(x * x) - sx ** 2 / m) * (S(y * y) - sy ** 2 / m))
        r[m < 50] = np.nan; return [float(np.nanmean(r[~new])), float(np.nanmean(r[new]))]
    with ThreadPoolExecutor(4) as ex: return dict(zip(pd.read_csv(CACHE / "ml_names.csv").iloc[:, 0], ex.map(one, range(X.shape[1]))))


def funnel(y=2026, h=20):
    """모델 하나의 학습 표본이 정해지는 과정의 행 수."""
    t = np.load(CACHE / "ml_tj.npy")[:, 0]; yb = np.load(CACHE / "ml_ybeg.npy"); ret, end = np.load(CACHE / f"ml_ret_{h}.npy"), np.load(CACHE / f"ml_end_{h}.npy"); cut = yb[y - 2011]
    a, b, c, d = np.searchsorted(t, [yb[0], cut - h - 2, cut, yb[y - 2010]]); r, e = np.isfinite(ret[a:b]), end[a:b] < cut
    return dict(전체=int(c - a), 시점=int(b - a), 정답=int(r.sum()), 매도=int((r & e).sum()), 채점=int(d - c), 채점일=int(len(np.unique(t[c:d]))))


def daily():
    """해마다 하루 평균 대상 종목 수."""
    t = np.load(CACHE / "ml_tj.npy")[:, 0]; yb = np.load(CACHE / "ml_ybeg.npy"); a = np.searchsorted(t, yb)
    return {str(2011 + i): float((a[i + 1] - a[i]) / len(np.unique(t[a[i]:a[i + 1]]))) for i in range(len(yb) - 1)}


def check(ns):
    """확인 코드의 결과를 실제 전략 코드(final_strategy3)의 결과와 맞춰 본다."""
    import final_strategy3 as F
    D, t, j = ns["D"], ns["t"], ns["j"]; H = F.scores(D); ct, cj, cs = F.candidates(D); k = ct == t; mine = ns["new"]
    assert set(cj[k]) == set(mine.index) and max(abs(mine[i] - v * 100) for i, v in zip(cj[k], cs[k])) < 1e-3, "신호 점수가 전략 코드와 다르다"
    assert all(abs(v - H[t, i] * 100) < 1e-3 for i, v in ns["hold"].items()), "보유 종목 점수가 전략 코드와 다르다"
    assert abs(ns["gap"]) < 1 and ns["pred"].shape and np.abs(ns["R"][ns["names"]].to_numpy() - ns["load"]("X")[ns["rows"]]).max() < 1e-6


if __name__ == "__main__":
    ns, out = run(show=True)
    check(ns); J = CACHE / "final3_tech_doc.json"
    if "steps" in sys.argv:
        if J.exists(): r = json.load(open(J, encoding="utf-8")); r["결과"], r["대상수"] = out, daily(); json.dump(r, open(J, "w", encoding="utf-8"), ensure_ascii=False)
    else:
        D, t, j = ns["D"], ns["t"], ns["j"]
        with ProcessPoolExecutor(5) as ex: fits = ex.map(refit, [(y, h) for y in (2013, 2016, 2020, 2023, 2026) for h in (5, 10, 20)]); ic = single_ic(); fits = list(fits)
        T = ns["T"]; nx = T[(T.종목명 == "피에이치에이") & (T.매수일 == "2026-05-15")].iloc[0]
        r = dict(결과=out, 팩터={k: [float(ns["F"].loc[j, k]) if k in ns["F"] else 1., float(ns["R"].loc[j, k])] for k in ns["names"]}, ic=ic, 재학습=fits, 표본=funnel(), 대상수=daily(), 다음=[nx.종목명, nx.매도일, float(nx["수익률%"])], 신호수=len(ns["new"]))
        json.dump(r, open(J, "w", encoding="utf-8"), ensure_ascii=False); print("\n", pd.DataFrame(fits).round(2).to_string(), r["표본"], r["다음"])
