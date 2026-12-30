"""확정 전략(final_strategy3.py)의 주문 목록을 만든다. 전날까지의 시세를 받은 뒤, 그날 마감 동시호가(15:20~15:30) 전에 실행한다.

  python orders.py                       내 계좌와 시세를 읽어 오늘 종가에 사고팔 종목을 보여 준다
  python orders.py --skip 012345         사거나 팔 수 없게 된 종목(상한가, 하한가, 거래정지 등)을 빼고 다시 계산한다. 여러 개면 띄어 쓴다
  python orders.py --date 2026-12-07     그날까지의 시세만으로 시험한다. 기록은 남기지 않는다

시세: 수집기(quant-krx-data)가 모은 자료를 읽기만 한다. 먼저 수집기의 update_all.cmd를 실행해 둔다.
내 계좌: account/holdings.csv. 한 줄에 '종목코드,주수'를 적고, 현금은 '현금,금액'으로 적는다. 없으면 빈 양식을 만든다. 사고판 뒤에는 직접 고친다.
화면: 목록을 만들면 대시보드(dashboard.py)를 브라우저로 연다. --no-open을 붙이면 열지 않는다. 계좌도 대시보드의 '내 계좌' 탭에서 고칠 수 있다.
기록: account/orders_날짜.txt와 .json. account/는 저장소에 올라가지 않는다.
계산은 cache/live에 따로 한다. 연구에 쓰는 cache/의 시세와 점수는 바꾸지 않는다.
모델: cache/ml_models에 저장된 그 해의 모델을 쓴다. 없으면(새해 첫 실행) 그 전해까지의 시세로 학습해 저장한다. 약 3~5분 걸린다.
"""
import argparse
import os
import socket
import subprocess
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":                                              # 아래 모듈들이 읽는 시세의 위치라서 불러오기 전에 정한다
    P = argparse.ArgumentParser(description="오늘 종가에 사고팔 종목"); P.add_argument("--skip", nargs="+", default=[], metavar="종목코드"); P.add_argument("--date", metavar="YYYY-MM-DD"); P.add_argument("--no-open", action="store_true"); ARGS = P.parse_args()
    os.environ["KRX_CACHE_DIR"] = str(HERE / "cache" / ("live_test" if ARGS.date else "live"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import contextlib
import csv
import io
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

import build_cache
import prep
import short_ml
from build_cache import CACHE, connect
from engine import COMMISSION
from final_strategy import signal
from final_strategy3 import DRY, FLOOR, LEAST, LOW, SLOTS, SMOOTH, SPARE, SWAP
from ml_account import ranks
from short_lib import Short
from short_ml import MIN_VALUE

ACCOUNT, MODELS, HORIZONS = HERE / "account", HERE / "cache" / "ml_models", (5, 10, 20)
BUY, SWITCH, SELL, NO, SHORT, DEAR, QUIT = "사기", "교체", "팔기만", "하지 않음", "현금 부족", "1주 값이 더 비쌈", "팔기"


# ---------------------------------------------------------------- 판단
def quits(held, none, traded):
    """점수가 5거래일 내내 없어서 팔 종목. none: 종목마다 점수가 며칠째 없는지. 그날 거래정지인 종목은 거래가 풀린 뒤에 판단한다."""
    return [j for j in held if none[j] >= DRY and traded[j]]


def decide(new, score, held, H, traded, below, out=()):
    """살 종목과 대신 팔 종목(없으면 None)의 짝. new: 보유하지 않은 신호 종목, score: 그 종목들의 점수, held: 보유 종목, H: 보유 종목의 5일 평균 점수, traded: 그날 거래된 종목, below: 종가가 250일선 아래인 종목(점수 차이가 없어도 바꾼다), out: 이미 팔기로 한 종목(quits)."""
    new = [new[k] for k in np.argsort(-np.asarray(score), kind="stable")] if len(new) else []; score = sorted(score, reverse=True); free = max(SLOTS - len(held) + len(out), 0)
    pairs = [(j, None) for j in new[:free]]
    for j, s, (h, out) in zip(new[free:], score[free:], sorted((H[j] - SWAP * below[j], j) for j in held if traded[j] and j not in out)):
        if not s > h + SWAP: break
        pairs.append((j, out))
    return pairs


def allot(pairs, cash, amount, skip=(), price=None, room=SLOTS):
    """짝마다 할 일과 살 금액. 판 돈은 그날 쓰지 못하므로 지금 있는 현금만 위에서부터 나눠 쓴다. skip: 사거나 팔 수 없게 된 종목. price: 1주를 사는 데 드는 돈. room: 오늘 새로 채울 수 있는 자리. 팔기로 한 종목을 못 팔면 그만큼 준다."""
    todo = []
    for j, out in pairs:
        money = min(amount, cash)
        if j in skip or out in skip or (out is None and room < 1): todo.append((NO, j, out, 0.)); continue
        if money < amount * LEAST: todo.append((SHORT if out is None else SELL, j, out, 0.)); continue
        if price is not None and money < price[j]: todo.append((DEAR, j, out, 0.)); continue
        todo.append((BUY if out is None else SWITCH, j, out, money)); cash -= money; room -= out is None
    return todo


# ---------------------------------------------------------------- 시세와 점수
def refresh(until):
    """수집기에 새 거래일이 있으면 계산용 시세를 다시 만든다."""
    db = connect("krx.sqlite3"); days = {y: f"{n}일, {d}까지" for y, n, d in db.execute("SELECT substr(trade_date, 1, 4), COUNT(*), MAX(trade_date) FROM collection_days WHERE kospi_rows > 0 AND trade_date <= ? GROUP BY 1", (until,))}; db.close()
    have, done = CACHE / "years.json", CACHE / "ready.json"; read = lambda f: json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if read(done) == days: return
    print("새 시세를 계산용으로 정리합니다.", flush=True); CACHE.mkdir(parents=True, exist_ok=True); done.unlink(missing_ok=True); old = read(have); todo = [int(y) for y, x in days.items() if old.get(y) != x or not (CACHE / f"prices_{y}.parquet").exists()]
    [f.unlink() for f in CACHE.glob("prices_*.parquet") if f.stem[-4:] not in days]
    with ProcessPoolExecutor(max(1, min(6, len(todo)))) as ex: list(ex.map(build_cache.dump_year, todo, [until] * len(todo)))
    have.write_text(json.dumps(days, ensure_ascii=False), encoding="utf-8")
    with open(CACHE / "log.txt", "w", encoding="utf-8") as f, contextlib.redirect_stdout(f): prep.main()
    done.write_text(json.dumps(days, ensure_ascii=False), encoding="utf-8")


def models(y, folder=None):
    """y년에 쓰는 모델 18개(예측 기간 3개 × 표본 6개)."""
    folder = folder or MODELS; F = [(h, s, folder / f"{h}{s:03d}_{y}.joblib") for h in HORIZONS for s in short_ml.SEEDS]
    if not all(f.exists() for *_, f in F):
        assert CACHE != HERE / "cache", "연구용 cache/에는 쓰지 않는다. python orders.py로 실행한다"
        print(f"{y}년에 쓸 모델을 학습합니다. 해마다 한 번이고 약 3~5분 걸립니다.", flush=True); folder.mkdir(parents=True, exist_ok=True)
        with open(CACHE / "log.txt", "a", encoding="utf-8") as f, contextlib.redirect_stdout(f): short_ml.build(); short_ml.label(HORIZONS)
        with ProcessPoolExecutor(short_ml.WORKERS) as ex:
            for (*_, f), m in zip(F, ex.map(short_ml.learn, [(y, h, s) for h, s, _ in F])): t = f.with_suffix(".tmp"); joblib.dump(m, t); os.replace(t, f)
    return {h: [joblib.load(f) for k, _, f in F if k == h] for h in HORIZONS}


def scores(S, folder=None):
    """마지막 거래일의 점수와 5일 평균 점수, 점수가 며칠째 없는지(5일까지만 센다). final_strategy3의 scores, absent와 같은 계산을 최근 며칠만 한다."""
    D = S.D; n = max(SMOOTH, DRY); a = D.T - n; X, tj, _ = short_ml.table(S, a); year = D.dates.year.to_numpy()[a + tj[:, 0]]; p = np.empty((len(HORIZONS), len(tj)), np.float32)
    for y in np.unique(year):
        w, M = year == y, models(int(y), folder)
        for q, h in enumerate(HORIZONS): p[q, w] = np.mean([m.predict(X[w]).astype(np.float32) for m in M[h]], 0)
    R = ranks(p, tj, (n, D.N)); Z = np.nan_to_num(R, nan=.5); return Z[-1], pd.DataFrame(Z).rolling(SMOOTH, min_periods=1).mean().to_numpy(np.float32)[-1], np.logical_and.accumulate(~np.isfinite(R[::-1])).sum(0)


def late(last):
    """마지막 시세 뒤로 어제까지의 평일 가운데 아직 받지 않은 날. 휴장일은 수집기가 0건으로 적어 둔다."""
    d, end = date.fromisoformat(last), datetime.now(timezone(timedelta(hours=9))).date() - timedelta(1); days = [str(d + timedelta(n)) for n in range(1, (end - d).days + 1) if (d + timedelta(n)).weekday() < 5]
    db = connect("krx.sqlite3"); got = {x for x, in db.execute("SELECT trade_date FROM collection_days WHERE trade_date > ?", (last,))}; db.close(); return [x for x in days if x not in got]


def hole(D):
    """최근 300거래일에 빠진 거래일이 있으면 그 앞뒤 날짜. 하루가 빠지면 기준가가 전날 종가와 다른 종목이 대부분이 된다."""
    for t in range(max(1, D.T - 300), D.T):
        a, b = D.base[t], D.rawclose[t - 1]; m = np.isfinite(a) & np.isfinite(b)
        if (np.abs(a[m] - b[m]) < .5).mean() < .5: return D.dates[t - 1].date(), D.dates[t].date()


# ---------------------------------------------------------------- 내 계좌
def holdings():
    """현금과 {종목코드: 주수}. 엑셀로 저장해 앞자리 0이 사라졌거나 쉼표가 들어 있어도 읽는다."""
    f = ACCOUNT / "holdings.csv"
    if not f.exists(): ACCOUNT.mkdir(exist_ok=True); f.write_text("종목코드,주수\n현금,0\n", encoding="utf-8-sig"); raise SystemExit(f"{f}에 빈 양식을 만들었습니다.\n'현금' 줄에 이 전략에 쓸 현금을, 그 아래에 이 전략으로 산 종목을 '종목코드,주수'로 한 줄씩 적은 뒤 다시 실행하세요.")
    raw = f.read_bytes()
    try: text = raw.decode("utf-8-sig")
    except UnicodeDecodeError: text = raw.decode("cp949")
    cash, own = None, {}
    for n, row in enumerate(csv.reader(io.StringIO(text)), 1):
        row = [x.strip() for x in row]
        if not any(row) or row[0] == "종목코드": continue
        try: v = int("".join(row[1:]).replace(",", "")); assert v >= 0
        except (ValueError, AssertionError): raise SystemExit(f"{f}의 {n}번째 줄을 읽을 수 없습니다: {','.join(row)}\n'종목코드,주수' 또는 '현금,금액'으로 적어 주세요.")
        code = row[0].zfill(6)
        if (row[0] == "현금" and cash is not None) or code in own: raise SystemExit(f"{f}에 {row[0]}이(가) 두 번 적혀 있습니다.")
        if row[0] == "현금": cash = v
        elif v: own[code] = v
    if cash is None: raise SystemExit(f"{f}에 '현금,금액' 줄이 없습니다.")
    return cash, own


def save(cash, own):
    """내 계좌를 고쳐 쓴다. 고치기 전 내용은 holdings_이전.csv에 남긴다. 대시보드가 쓴다."""
    f = ACCOUNT / "holdings.csv"; ACCOUNT.mkdir(exist_ok=True); t = f.with_suffix(".tmp"); t.write_text("종목코드,주수\n" + f"현금,{cash}\n" + "".join(f"{c},{n}\n" for c, n in own.items()), encoding="utf-8-sig")
    if f.exists(): (ACCOUNT / "holdings_이전.csv").write_bytes(f.read_bytes())
    os.replace(t, f)


# ---------------------------------------------------------------- 주문 목록
def report(S, cash, own, skip=(), folder=None):
    """주문 목록에 들어갈 모든 값. words가 글로, dashboard.py가 화면으로 보여 준다. 그대로 json으로 저장할 수 있다."""
    D, t = S.D, S.D.T - 1; code = {c: j for j, c in enumerate(D.tickers)}; day = f"{D.dates[t]:%Y-%m-%d}"
    if x := [c for c in [*own, *skip] if c not in code]: raise SystemExit(f"시세에 없는 종목코드입니다: {', '.join(x)}")
    px = D.rawclose[t]; below = D.aclose[t] < D.ma250[t]; held = {code[c]: n for c, n in own.items()}; live = np.isfinite(D.aopen[t])
    if x := [f"{D.names[j]}({D.tickers[j]})" for j in held if not np.isfinite(px[j])]: raise SystemExit(f"{day}에 시세가 없는 보유 종목입니다: {', '.join(x)}\n상장폐지됐다면 account/holdings.csv에서 지우고, 받은 돈을 현금에 더해 주세요.")
    now, avg, none = scores(S, folder); out = quits(held, none, live); bad = {code[c] for c in skip}; sig = np.flatnonzero(signal(D)[t] & (px >= FLOOR)); new = [j for j in sig.tolist() if j not in held]; good = [j for j in new if now[j] >= LOW]; pairs = decide(good, [now[j] for j in good], list(held), avg, live, below, out)
    stock = sum(n * px[j] for j, n in held.items()); total = cash + stock; amount = total / (SLOTS + SPARE); gone = [j for j in out if j not in bad]; todo = [(QUIT if j in gone else NO, None, j, 0.) for j in out] + allot(pairs, cash, amount, bad, px * (1 + COMMISSION), SLOTS - len(held) + len(gone))
    one = lambda j, s: dict(code=str(D.tickers[j]), name=str(D.names[j]), score=int(f"{s[j] * 100:.0f}"), price=int(px[j])); why = lambda j: "" if not none[j] else "거래정지" if not live[j] else f"20일 평균 거래대금 {D.val20[t, j] / 1e8:.1f}억원" if D.val20[t, j] < MIN_VALUE else f"주가 {FLOOR:,}원 미만" if px[j] < FLOOR else "최근 20거래일 안에 거래정지" if D.eligible[t, j] == 0 else "지표가 모자람"
    mine = lambda j: one(j, avg) | dict(shares=held[j], value=int(held[j] * px[j]), none=int(none[j]), why=why(j), live=bool(live[j]), below=bool(below[j]))
    weak = min((j for j in held if live[j] and j not in out), key=lambda j: avg[j] - SWAP * below[j], default=None); new.sort(key=lambda j: -now[j])
    return dict(day=day, total=int(total), stock=int(stock), cash=int(cash), amount=int(amount), after=int(cash - sum(m for *_, m in todo) + sum(held[o] * px[o] for what, _, o, _ in todo if what in (SWITCH, SELL, QUIT))), skip=list(skip), rule=dict(slots=SLOTS, swap=round(SWAP * 100), dry=DRY, low=round(LOW * 100)),
                todo=[dict(what=what, buy=None if j is None else one(j, now) | dict(shares=int(m // (px[j] * (1 + COMMISSION)))), sell=None if o is None else mine(o), money=int(m), part=bool(0 < m < amount * .999)) for what, j, o, m in todo],
                held=[mine(j) for j in sorted(held, key=lambda j: avg[j])], signals=[one(j, now) | dict(low=j not in good) for j in new], weak=None if weak is None else mine(weak))


def words(V):
    """report의 값을 글로 쓴다."""
    day, held, new = V["day"], V["held"], V["signals"]; name = lambda x: f"{x['name']}({x['code']})"; won = lambda v: f"{v:,}원"; pt = lambda x: f"{x['score']}점"
    L = [f"{day} 다음 거래일의 종가 주문 (시세는 {day} 종가까지)", f"내 계좌 {won(V['total'])}: 주식 {len(held)}종목 {won(V['stock'])}, 현금 {won(V['cash'])}. 한 종목에 {won(V['amount'])}", ""]
    if len(held) > SLOTS: L += [f"주의: 보유 종목이 {SLOTS}개보다 많습니다. 이 전략으로 산 종목만 적었는지 확인하세요.", ""]
    for n, x in enumerate(V["todo"], 1):
        what, b, o = x["what"], x["buy"], x["sell"]
        L.append(f"{n}. {what}" + (" (현금이 모자라 남은 만큼만 산다)" if x["part"] else "")); L += [f"   팔기  {name(o)}  {o['shares']:,}주 모두 (" + (f"점수가 {V['rule']['dry']}거래일 내내 없음. {o['why']})" if what == QUIT else f"5일 평균 {pt(o)}{', 250일선 아래' if o['below'] else ''})")] if what in (SWITCH, SELL, QUIT) else []
        if what in (BUY, SWITCH): L += [f"   사기  {name(b)}  {won(x['money'])}어치 ({pt(b)}, {day} 종가 {won(b['price'])}이면 {b['shares']:,}주)"]
        elif what == SELL: L += [f"   현금이 모자라 {name(b)}은 사지 않는다. 빈자리는 다음 신호로 채운다", f"   멈춤  {b['name']}: 상한가이거나 거래정지이면 팔지도 않는다"]
        elif what == QUIT: L.append("   살 종목이 없어도 판다")
        elif b is None: L.append(f"   {name(o)}: 팔 수 없다고 적은 종목. 팔 수 있는 날에 다시 판다")
        else: L.append(f"   {name(b)}: " + {NO: "사거나 팔 수 없다고 적은 종목이 있음" if {b["code"], o and o["code"]} & {*V["skip"]} else "팔지 못한 종목이 있어 빈자리가 없음", SHORT: "살 현금이 모자람", DEAR: "넣을 금액이 1주 값보다 적음"}[what] + ("" if o is None else f". {name(o)}도 팔지 않는다"))
        L.append("")
    if not V["todo"]: L += ["할 일이 없습니다. " + ("새 매수 신호가 없습니다." if not new else f"새 매수 신호의 점수가 모두 {V['rule']['low']}점보다 낮습니다." if new[0]["low"] else "거래할 수 있는 보유 종목이 없습니다." if V["weak"] is None else f"가장 좋은 신호 {name(new[0])} {pt(new[0])}, 가장 약한 보유 종목 {name(V['weak'])} {pt(V['weak'])}. " + ("250일선 아래로 내려간 종목이라 신호의 점수가 더 높기만 하면 바꿉니다." if V["weak"]["below"] else f"{SWAP * 100:.0f}점 넘게 차이가 나야 바꿉니다.")), ""]
    if ask := [(x["buy"] or x["sell"])["code"] for x in V["todo"] if x["what"] in (BUY, SWITCH, SELL, QUIT)]:
        L += ["주문 전에 확인할 것", "   살 종목: 상한가이거나 거래정지이면 멈춤 (짝지은 종목도 팔지 않는다)", "   팔 종목: 하한가이거나, 거래정지이거나, 매도 가능 수량이 없으면 멈춤 (짝지은 종목도 사지 않는다)", f"   멈춘 것이 있으면 그 종목을 빼고 다시 계산한다. 예: python orders.py --skip {' '.join([*V['skip'], ask[0]])}", "   주수는 금액을 동시호가의 예상 체결가로 나눠 정하고, 15:20~15:30에 주문한다", ""]
        L += [f"모두 체결되면 현금은 약 {won(V['after'])}. account/holdings.csv를 실제 체결 내용으로 고친다", ""]
    L.append("보유 종목 (5일 평균 점수가 낮은 순. 점수가 없는 날은 50점)"); L += [f"   {pt(x):>4}  {name(x)}  {x['shares']:,}주  {won(x['value'])}" + (f"  점수 없음 {x['none']}일째, {x['why']}" if x["none"] else "") + ("  250일선 아래" if x["below"] else "") for x in held] or ["   없음"]
    L.append(f"매수 신호 {len(new)}개 (점수순)"); L += [f"   {pt(x):>4}  {name(x)}  {won(x['price'])}" + (f"  {V['rule']['low']}점보다 낮아 사지 않음" if x["low"] else "") for x in new[:12]] or ["   없음"]
    return "\n".join(L)


def main():
    sys.stdout.reconfigure(errors="replace"); cash, own = holdings(); refresh(ARGS.date or "9999-12-31"); S = Short(); last = str(S.D.dates[-1].date()); warn = []
    if g := hole(S.D): raise SystemExit(f"{g[0]}과 {g[1]} 사이의 거래일 시세가 빠져 있습니다. 수집기를 다시 실행한 뒤 시도하세요.")
    if not ARGS.date and (x := late(last)): warn = [f"주의: 받지 않은 시세가 있습니다({', '.join(x)}). 아래는 {last}까지의 시세로 만든 늦은 목록입니다. 수집기를 실행한 뒤 다시 시도하세요."]
    V = report(S, cash, own, [c.zfill(6) for c in ARGS.skip]) | dict(warn=warn, made=f"{datetime.now():%Y-%m-%d %H:%M}"); text = "\n".join([*(x for w in warn for x in (w, "")), words(V)]); print("\n" + text)
    if ARGS.date: return
    ACCOUNT.mkdir(exist_ok=True)
    for f, x in ((".txt", text + "\n"), (".json", json.dumps(V, ensure_ascii=False, indent=1))): (ACCOUNT / f"orders_{V['day']}{f}").write_text(x, encoding="utf-8")
    if not ARGS.no_open: show()


def show(port=8510):
    """대시보드를 연다. 켜져 있지 않으면 새 창에서 켠다."""
    with socket.socket() as s: on = s.connect_ex(("127.0.0.1", port)) == 0
    if on: webbrowser.open(f"http://127.0.0.1:{port}")
    else: subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(HERE / "dashboard.py")], cwd=HERE, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))


if __name__ == "__main__": main()
