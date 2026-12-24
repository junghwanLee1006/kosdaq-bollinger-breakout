"""모의 운용: 기본 모델과 '3일 유지 돌파'를 1,000만원짜리 가상 계좌 두 개로 굴리며 주문과 결과를 나란히 기록한다.

실행: python paper.py     시세를 갱신한 뒤 실행하면 새 거래일만 이어서 처리한다. 결과가 정해진 기록은 고치지 않는다.
기록: paper/state.json(원본), paper/report.html(보고서), paper/trades.csv, paper/equity.csv, paper/model_연도.joblib(그 해에 쓰는 모델)
시세 행렬은 cache/paper에 따로 둔다. 다른 실험이 쓰는 cache/의 파일은 건드리지 않는다.

기본 모델: 그 주 마지막 거래일의 종가로 순위를 매겨 상위 종목을 사고, 순위가 하위 50%로 내려가거나 대상에서 빠지면 판다.
3일 유지 돌파: 코스닥에서 250일 1.65σ 상단을 돌파하고 3거래일 연속 그 위에서 마감한 종목(이격 27% 미만, 회전율 4.3% 미만)을 사서 40거래일 뒤 판다. 매일 확인한다.
공통: 매도 주문은 팔릴 때까지 유지한다. 결정한 다음 거래일의 평균 가격(시·고·저·종가 평균)에 호가 1단위 + 0.1%를 더 불리하게 체결. 수수료와 세금 포함. 한 종목은 계좌의 1/20과 20일 평균 거래대금의 0.1% 중 작은 금액까지.
"""
import contextlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("KRX_CACHE_DIR", str(HERE / "cache" / "paper"))       # 아래 모듈들이 읽는 캐시 위치. 불러오기 전에 정해야 한다
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np

import build_cache
import ml_account as A
import prep
import short_ml
from build_cache import CACHE, connect
from engine import COMMISSION
from final_strategy import K, MAX_GAP, MAX_TURNOVER
from hold3 import GROUPS, signal
from short_lib import Short

OUT = Path(os.environ.get("PAPER_DIR", HERE / "paper"))
KST = timezone(timedelta(hours=9))
MODEL, BREAK = "기본 모델", "3일 유지 돌파"
MONEY, SLOTS, CAP, HOLD, SELL, TOP, HORIZONS = 10_000_000, 20, .001, 40, .5, .9, (5, 10, 20)
KEEP = 3
RULES = dict(시작자금=MONEY, 종목수=SLOTS, 매수한도=CAP, 돌파_상단=K, 돌파_유지일=KEEP, 돌파_이격=MAX_GAP, 돌파_회전율=MAX_TURNOVER, 돌파_보유일=HOLD, 모델_매도순위=SELL, 모델_매수순위=TOP, 모델수=len(short_ml.SEEDS), 최소주가=short_ml.MIN_PRICE, 최소거래대금=short_ml.MIN_VALUE)


# ---------------------------------------------------------------- 시세와 모델
def refresh():
    """원본에 새 거래일이 있으면 모의 운용 전용 캐시를 다시 만든다. 원본 시세는 읽기만 한다."""
    db = connect("krx.sqlite3"); days = dict(db.execute("SELECT substr(trade_date, 1, 4), COUNT(*) FROM collection_days WHERE kospi_rows > 0 GROUP BY 1")); db.close()
    read = lambda f: json.loads(f.read_text()) if f.exists() else {}
    have, ready = CACHE / "years.json", CACHE / "ready.json"
    if read(ready) == days: return
    print("새 시세로 지표를 계산합니다(1~3분).", flush=True); CACHE.mkdir(parents=True, exist_ok=True); ready.unlink(missing_ok=True)
    old = read(have); todo = [int(y) for y, n in days.items() if old.get(y) != n or not (CACHE / f"prices_{y}.parquet").exists()]
    with ProcessPoolExecutor(max(1, min(6, len(todo)))) as ex: list(ex.map(build_cache.dump_year, todo))
    have.write_text(json.dumps(days))
    with open(CACHE / "log.txt", "w", encoding="utf-8") as f, contextlib.redirect_stdout(f): prep.main(); short_ml.build()
    ready.write_text(json.dumps(days))


def models(y):
    """y년에 쓰는 모델 18개(예측 기간 3 × 표본 6). 그 해 첫 거래일 전까지의 자료로 한 번 배워 기록과 함께 저장해 둔다."""
    f = OUT / f"model_{y}.joblib"
    if not f.exists():
        print(f"{y}년에 쓸 모델 18개를 학습합니다(1~3분, 해마다 한 번).", flush=True); short_ml.label(HORIZONS)
        with ProcessPoolExecutor(short_ml.WORKERS) as ex: m = list(ex.map(short_ml.learn, [(y, h, s) for h in HORIZONS for s in short_ml.SEEDS]))
        OUT.mkdir(exist_ok=True); tmp = f.with_suffix(".tmp"); joblib.dump(m, tmp); os.replace(tmp, f)
    return joblib.load(f)


def rank_table(D, t0):
    """t0일부터의 모델 순위(날짜 × 종목, 1이 가장 좋음, 대상이 아니면 빈칸)."""
    X, tj = np.load(CACHE / "ml_X.npy", mmap_mode="r"), np.load(CACHE / "ml_tj.npy"); k = np.searchsorted(tj[:, 0], t0); X, tj = X[k:], tj[k:]; year = D.dates.year.to_numpy()[tj[:, 0]]
    P = np.empty((len(HORIZONS), len(tj)), np.float32); n = len(short_ml.SEEDS)
    for y in np.unique(year):
        w = slice(*np.searchsorted(year, [y, y + 1])); m = models(int(y)); x = np.asarray(X[w])
        for q in range(len(HORIZONS)): P[q, w] = np.mean([v.predict(x).astype(np.float32) for v in m[q * n:q * n + n]], 0)
    return A.ranks(P, tj - [t0, 0], (D.T - t0, D.N))


class Market:
    """하루하루의 시세와 거래 가능 여부. rank(t)는 t일 종가 기준 모델 순위로, 만든 뒤에 넣어 준다."""
    def __init__(self, since=0):
        S = self.S = Short(); D = self.D = S.D; self.code = {c: j for j, c in enumerate(D.tickers)}; self.C = S.C
        with np.errstate(all="ignore"):
            self.ok = S.trade & ~D.pend & ~((D.ahigh == D.alow) & (D.rawopen <= D.base * (1 - D.lim + .005)[:, None]))      # 팔 수 있는 날: 거래정지, 하한가 잠김, 미상장 신주 제외
            self.adj = S.C / D.rawclose; self.px = (S.O + S.H + S.L + S.C) / 4 / self.adj
        self.slip = A.tick_ratio(D) + .001; self.sig = signal(D, KEEP, GROUPS[2]); self.index = D.index.ffill()
        week = np.asarray(D.dates.to_period("W").astype(str)); self.week_end = [bool(x) for x in week[1:] != week[:-1]] + [None]
        self.end, self.gap = D.T, None
        for i in range(max(1, since), D.T):                           # 거래일이 빠졌으면 기준가가 전일 종가와 다른 종목이 대부분이다(정상 97% 이상, 하루 빠지면 15% 이하)
            a, b = D.base[i], D.rawclose[i - 1]; m = np.isfinite(a) & np.isfinite(b)
            if (np.abs(a[m] - b[m]) < .5).mean() < .5: self.end, self.gap, self.week_end[i - 1] = i, (self.day(i - 1), self.day(i)), None; break

    def day(self, t): return str(self.D.dates[t].date())

    def shares(self, p, code, i):
        """매수 뒤의 분할·병합·증자를 반영한 i일의 주식 수."""
        j = self.code[code]; return p["주수"] * self.adj[i, j] / self.adj[self.D.day(p["매수일"]), j]


def closed_rest_of_week(day):
    """그날 뒤로 그 주의 남은 평일이 모두 휴장으로 확인됐는지. 아직 모르면 None."""
    d = date.fromisoformat(day); rest = [str(d + timedelta(n)) for n in range(1, 5 - d.weekday())]; db = connect("krx.sqlite3")
    rows = dict(db.execute(f"SELECT trade_date, kospi_rows FROM collection_days WHERE trade_date IN ({','.join('?' * len(rest))})", rest)); db.close()
    return True if all(rows.get(x) == 0 for x in rest) else None


def not_collected(day):
    """그날 뒤로 어제까지의 평일 가운데 아직 시세를 받지 않은 날."""
    d, end = date.fromisoformat(day), datetime.now(KST).date() - timedelta(1); days = [str(d + timedelta(n)) for n in range(1, (end - d).days + 1) if (d + timedelta(n)).weekday() < 5]; db = connect("krx.sqlite3")
    have = {x for x, in db.execute("SELECT trade_date FROM collection_days WHERE trade_date > ?", (day,))}; db.close(); return [x for x in days if x not in have]


# ---------------------------------------------------------------- 전략별 판단: 팔 종목과 살 후보(좋은 순서)
def pick_model(M, t, a):
    r = M.rank(t); n = np.isfinite(r).sum(); place = lambda j: f"{n:,}개 중 {int((r > r[j]).sum()) + 1:,}위"; sell = []
    for c in a["보유"]:
        j = M.code[c]
        if not np.isfinite(r[j]): sell.append((c, "대상에서 빠짐"))
        elif r[j] < SELL: sell.append((c, place(j)))
    u = np.flatnonzero(np.isfinite(r) & (r > TOP)); u = u[np.argsort(-r[u])]
    return sell, [(M.D.tickers[j], place(j)) for j in u]


def pick_break(M, t, a):
    held = lambda p: t - M.D.day(p["매수일"]) + 1; sell = [(c, f"{held(p)}거래일 보유") for c, p in a["보유"].items() if held(p) >= HOLD]
    u = np.flatnonzero(M.sig[t]); u = u[np.random.default_rng(int(M.day(t).replace("-", ""))).permutation(len(u))]                 # 자리가 모자라면 추첨. 순서는 날짜로 고정돼 있어 다시 돌려도 같다
    return sell, [(M.D.tickers[j], f"이격 {(M.D.aclose[t, j] / M.D.ma250[t, j] - 1) * 100:.0f}%, 이날 신호 {len(u)}개") for j in u]


PICK = {MODEL: (pick_model, True), BREAK: (pick_break, False)}                     # (판단 함수, 주 1회인지)


# ---------------------------------------------------------------- 계좌
def new(M, t):
    acc = {n: dict(현금=float(MONEY), 보유={}, 결정일=None) for n in PICK}
    return dict(규칙=RULES, 시작일=M.day(t), 처리일=M.day(t), 계좌=acc, 주문=[], 잔고=[dict(날짜=M.day(t), KOSPI=float(M.index.KOSPI.iloc[t]), KOSDAQ=float(M.index.KOSDAQ.iloc[t]), **{n: [MONEY, MONEY, 0] for n in PICK})])


def value(M, a, t): return a["현금"] + sum(M.shares(p, c, t) * M.D.rawclose[t, M.code[c]] for c, p in a["보유"].items())


def plan(M, st, name, t, now):
    """t일 종가로 다음 거래일 주문을 정해 적는다."""
    a, D = st["계좌"][name], M.D; sell, cand = PICK[name][0](M, t, a); each = value(M, a, t) / SLOTS
    order = lambda side, c, n, why: st["주문"].append(dict(전략=name, 구분=side, 코드=c, 종목=str(D.names[M.code[c]]), 결정일=M.day(t), 기록=now, 주문주수=n, 기준가=int(D.rawclose[t, M.code[c]]), 이유=why, 결과=None))
    for c, why in sell:
        if not a["보유"][c].get("매도중"): a["보유"][c]["매도중"] = True; order("매도", c, round(M.shares(a["보유"][c], c, t)), why)      # 매도 주문은 팔릴 때까지 유지하므로 한 번만 적는다
    leave = [c for c, p in a["보유"].items() if p.get("매도중") and M.S.trade[t, M.code[c]]]; cash = a["현금"] + sum(M.shares(a["보유"][c], c, t) * D.rawclose[t, M.code[c]] for c in leave); free = SLOTS - len(a["보유"]) + len(leave)      # 거래정지 중인 종목의 자리는 비지 않는 것으로 센다
    for c, why in cand:
        if free <= 0 or cash < each * .2: break
        if c in a["보유"]: continue
        j = M.code[c]; n = int(min(each, cash, CAP * D.val20[t, j]) // D.rawclose[t, j])
        if n < 1: continue                                           # 1주도 살 수 없는 비싼 종목은 다음 후보로 넘어간다
        order("매수", c, n, why); cash -= n * D.rawclose[t, j]; free -= 1
    a["결정일"] = M.day(t)


def settle(M, st, name, i):
    """i일에 주문을 체결하고 종가로 평가한다."""
    a, D, t, day = st["계좌"][name], M.D, i - 1, M.day(i); todo = [o for o in st["주문"] if o["전략"] == name and o["결과"] is None]
    done = lambda o, what, **k: o.update(결과=what, 체결일=day, 제때=o["기록"] < f"{day}T09:00", **k)
    def out(c, px, slip):
        p = a["보유"].pop(c); n = M.shares(p, c, i if np.isfinite(M.C[i, M.code[c]]) else t); got = round(n * px * (1 - slip) * (1 - COMMISSION - D.tax[i])); a["현금"] += got
        return dict(체결주수=round(n), 체결가=round(px, 1), 금액=got, 비용=round(n * px - got), 매수일=p["매수일"], 매수금액=p["금액"], 손익=got - p["금액"], 수익률=got / p["금액"] - 1)
    for c in [c for c in a["보유"] if not np.isfinite(M.C[i, M.code[c]])]:             # 상장폐지: 마지막 종가보다 1% 낮게 정리
        o = next((o for o in todo if o["코드"] == c), None)
        if o is None: o = dict(전략=name, 구분="매도", 코드=c, 종목=a["보유"][c]["종목"], 결정일=M.day(t), 기록=st["지금"], 주문주수=round(M.shares(a["보유"][c], c, t)), 기준가=int(D.rawclose[t, M.code[c]]), 이유="상장폐지", 결과=None); st["주문"].append(o)
        done(o, "체결", **out(c, D.rawclose[t, M.code[c]], .01))
    for o in todo:
        j = M.code[o["코드"]]; px, slip = M.px[i, j], M.slip[i, j]
        if o["결과"] or o["구분"] != "매도": continue
        if M.ok[i, j]: done(o, "체결", **out(o["코드"], px, slip))
        else: o["미룸"] = o.get("미룸", 0) + 1                           # 거래정지, 하한가 잠김, 미상장 신주: 다음 거래일에 다시 낸다
    for o in todo:
        j = M.code[o["코드"]]; px, slip = M.px[i, j], M.slip[i, j]
        if o["결과"] or o["구분"] != "매수": continue
        if len(a["보유"]) >= SLOTS: done(o, "자리 없음"); continue
        if not M.S.can_open[i, j]: done(o, "못 삼(상한가)" if M.S.trade[i, j] else "못 삼(거래정지)"); continue
        one = px * (1 + slip) * (1 + COMMISSION); n = int(min(o["주문주수"] * M.adj[i, j] / M.adj[t, j] + 1e-6, a["현금"] // one))
        if n < 1: done(o, "현금 부족"); continue
        paid = round(n * one); a["현금"] -= paid; a["보유"][o["코드"]] = dict(종목=o["종목"], 주수=n, 매수일=day, 금액=paid, 이유=o["이유"]); done(o, "체결", 체결주수=n, 체결가=round(px, 1), 금액=paid, 비용=round(paid - n * px))
    for c, p in a["보유"].items(): p["지금주수"], p["지금가격"] = round(M.shares(p, c, i)), int(D.rawclose[i, M.code[c]]); p["평가"] = round(M.shares(p, c, i) * D.rawclose[i, M.code[c]])
    return [round(value(M, a, i)), round(a["현금"]), len(a["보유"])]


def advance(M, st, now):
    """마지막으로 처리한 날부터 새 거래일을 하루씩 따라간다. 결정은 그날까지의 자료만 쓴다."""
    t = M.D.day(st["처리일"]); st["지금"] = now
    while True:
        for name, (_, weekly) in PICK.items():
            if st["계좌"][name]["결정일"] != M.day(t) and (not weekly or M.week_end[t] or M.day(t) == st["시작일"]): plan(M, st, name, t, now)
        if t + 1 >= M.end: break
        t += 1; row = dict(날짜=M.day(t), KOSPI=float(M.index.KOSPI.iloc[t]), KOSDAQ=float(M.index.KOSDAQ.iloc[t]))
        for name in PICK: row[name] = settle(M, st, name, t)
        st["잔고"].append(row); st["처리일"] = M.day(t)
    st.pop("지금"); return st


def save(st):
    OUT.mkdir(exist_ok=True); f = OUT / "state.json"; tmp = OUT / "state.tmp"; tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    if f.exists(): shutil.copyfile(f, OUT / "state_prev.json")                               # 직전 기록 한 벌을 남긴다
    os.replace(tmp, f)


def main():
    sys.stdout.reconfigure(errors="replace"); import paper_report
    refresh(); f = OUT / "state.json"; st = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    if st and st["규칙"] != RULES: raise SystemExit(f"규칙이 기록을 시작할 때와 다릅니다. 섞이지 않도록 멈췄습니다. 새 규칙으로 시작하려면 {OUT} 폴더의 이름을 바꿔 두고 다시 실행하세요.\n시작할 때 {st['규칙']}\n지금 {RULES}")
    dates = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))["dates"]; last = dates[-1]; notes = []; rest = closed_rest_of_week(last)
    if st and st["처리일"] > last: raise SystemExit(f"기록은 {st['처리일']}까지 있는데 시세는 {last}까지뿐입니다. 시세 자료를 확인하세요.")
    if st is None or st["처리일"] < last or (rest and st["계좌"][MODEL]["결정일"] != last):
        print("주문과 계좌를 계산합니다.", flush=True); t0 = len(dates) - 1 if st is None else dates.index(st["처리일"]); M = Market(since=max(1, t0 - 260 if st is None else t0)); M.week_end[-1] = M.week_end[-1] or rest
        if M.gap: notes.append(f"{M.gap[0]}과 {M.gap[1]} 사이의 거래일 시세가 빠져 있어 {M.gap[0]}까지만 처리했습니다. 시세를 다시 받은 뒤 실행하세요.")
        if st is None and M.gap: raise SystemExit(notes[0])
        R = rank_table(M.D, t0); M.rank = lambda t: R[t - t0]
        if not np.isfinite(M.D.index.iloc[t0:M.end].to_numpy()).all(): notes.append("코스피·코스닥 지수에 빈 날이 있어 직전 값으로 채웠습니다. 지수 시세도 함께 갱신하세요.")
        st = advance(M, st or new(M, t0), datetime.now(KST).isoformat(timespec="seconds")); save(st)
    late = not_collected(last)
    if late: notes.append(f"{last}까지의 시세로 계산했습니다. 그 뒤 평일 {len(late)}일의 시세를 아직 받지 않았습니다. {build_cache.DATA.parent / 'update_all.cmd'}로 갱신한 뒤 다시 실행하세요.")
    paper_report.write(st, OUT, notes, old=bool(late))


if __name__ == "__main__":
    main()
