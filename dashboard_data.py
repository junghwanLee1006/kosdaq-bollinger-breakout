"""대시보드(dashboard.py)가 보여 줄 백테스트 자료를 만든다. 전략을 바꾼 뒤 한 번 실행한다. 약 1분.
  python dashboard_data.py
cache/dashboard.npz: 규칙의 숫자를 조금씩 흔든 계좌 200개의 날마다의 자산과 코스닥, 코스피. 신호의 30%를 놓친다고 본다(final_strategy3.py shake와 같은 계좌).
cache/dashboard.json: 크게 번 종목을 뺀 결과, 계좌 크기별 비용, 종목 이름
거래 목록과 규칙을 바꿨을 때의 결과는 results/에 있는 것을 그대로 쓴다. 연구용 시세(2026-12-07까지)만 읽는다."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import compare as K
import final_strategy3 as F
from build_cache import CACHE, TRIALS
from engine import stats

FILES = CACHE / "dashboard.npz", CACHE / "dashboard.json"
SEEDS, TOP = 200, (1, 3)


def main():
    D = F.Data(); tags = K.ready(D, {K.BASE: {}}); a, b = D.day(F.PERIODS["전체"][0]), D.day(F.PERIODS["전체"][1], "right"); ix = D.dates[a:b]
    with ProcessPoolExecutor(K.WORKERS, initializer=K.init, initargs=("idea_example", tags)) as ex:
        E = np.vstack([c for _, c in ex.map(K.curve, [(K.BASE, s) for s in K.parts(SEEDS)])]); T = {}
        for _, p, g in ex.map(K.gains, [(K.BASE, p, s) for p in K.PS for s in K.parts(100)]): T[p] = T.get(p, pd.Series(dtype=float)).add(g, fill_value=0)
        best = {p: g.sort_values(ascending=False).index[:max(TOP)].astype(int).tolist() for p, g in T.items()}
        d = K.frame(ex, [(K.BASE, p, s, best[p][:n] or None, f"{n}") for n in (0, *TOP) for p in K.PS for s in K.parts(100)])
    assert E.shape == (SEEDS, len(ix)), E.shape
    lucky = [dict(뺀종목=n, 기간=p, 연수익=float(d[(d.규칙 == f"{K.BASE}{n}") & (d.기간 == p)].연수익.mean()), 종목=[str(D.names[j]) for j in best[p][:n]]) for n in (0, *TOP) for p in K.PS]
    sys.path.append(str(TRIALS.parent)); import size_check; per, cost = size_check.table(D, F.account(D, F.candidates(D), F.scores(D), *F.PERIODS["전체"])[1])
    I = {m: D.index[m].reindex(ix).ffill().to_numpy() for m in ("KOSDAQ", "KOSPI")}
    np.savez_compressed(FILES[0], days=ix.strftime("%Y-%m-%d").to_numpy().astype(str), accounts=E.astype(np.float32), **I)
    names = {str(c): str(n) for c, n in zip(D.tickers, D.names)}
    FILES[1].write_text(json.dumps(dict(until=f"{ix[-1]:%Y-%m-%d}", lucky=lucky, trades_a_year=per, cost=cost.to_dict("records"), names=names), ensure_ascii=False), encoding="utf-8")
    q = pd.DataFrame([stats(pd.Series(e, ix)) for e in E]).mean(); print("전체 기간 평균: 연", round(q.CAGR, 1), "%, 최대 하락", round(q.MDD, 1), "%, 샤프", round(q.Sharpe, 2)); print(pd.DataFrame(lucky).round(1).to_string(index=False)); print([round(f.stat().st_size / 1e6, 1) for f in FILES], "MB")


if __name__ == "__main__": main()
