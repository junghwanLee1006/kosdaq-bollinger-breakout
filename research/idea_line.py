"""상단선 배수 1.65가 성과에서만 튀는 까닭을 본다. 1.65는 정규분포에서 위쪽 5%를 가르는 값(1.645)이라 자료를 뒤져 고른 숫자가 아니다.
묻는 것: 옆 값(1.5~1.8)과의 성과 차이가 신호의 질에서 오는가, 크게 번 몇 종목이 걸렸는지에서 오는가.
  python research/idea_line.py          선 위에 있는 날의 비율과, 배수마다 신호의 그 뒤 수익
  python compare.py idea_line [all]     계좌 비교(크게 번 두 종목을 뺀 것 포함)
결과(2026-12-30): 1.65를 그대로 둔다. 신호의 40거래일 초과수익은 1.0~2.3σ 어디서나 3.3~3.6%(오차 0.2~0.4)로 같다. 신호가 특정 배수에 기대지 않는다.
계좌 성과는 1.55~1.7σ가 완만한 언덕이고 1.65가 꼭대기다. 신호의 질이 같으므로 꼭대기의 몫은 걸린 종목의 운으로 보고, 기대 수익은 배수를 1.5~1.8로 흔든 평균으로 말한다.
주가는 추세가 있어 정규분포를 따르지 않는다. 1.65σ 위에 있는 날은 5%가 아니라 15%다."""
import numpy as np

LINES = (1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8); BIG = ("시지메드텍", "하이드로리튬")
def small(D, t, j, r): return ~np.isin(D.names[j].astype(str), BIG)


IDEAS = {f"{k}σ": dict(signal=dict(k=k)) for k in LINES} | {f"{k}σ, 두 종목 뺌": dict(signal=dict(k=k), keep=small) for k in LINES}


def signals():
    import _root
    import final_strategy3 as F
    import pandas as pd
    from final2_doc_data import _G, model, picks
    D = F.Data(); _G["R"] = model(D); a, C, A, B = D.day("2013-01-10"), D.aclose, D.ma250, D.sd250; K = D.index["KOSDAQ"].ffill().to_numpy(); U = D.universe(min_value=3e8, min_price=1000) & D.kosdaq; U[:a] = False; z = ((C - A) / B)[U]; z = z[np.isfinite(z)]
    print("선 위에 있는 날의 비율(%). 정규분포라면", {k: round(float(np.mean(z > k) * 100), 1) for k in (1.0, 1.5, 1.65, 1.8, 2.0)}, "1.65 위는 5%")
    o = []
    for k in (1.0, 1.3, *LINES, 2.0, 2.3):
        t, j, s = picks(D, k=k); w = (t >= a) & (t < D.T - 41) & (s >= F.LOW) & (D.rawclose[t, j] >= 1000); t, j, s = t[w], j[w], s[w]; n = t + 1; x = (C[n + 40, j] / C[n, j] - K[n + 40] / K[n]) * 100; ok = np.isfinite(x); x, t, s = x[ok], t[ok], s[ok]; y = D.dates[t].year; q = lambda m: (round(float(x[m].mean()), 1), round(float(x[m].std() / m.sum() ** .5), 1))
        o.append((k, len(x), *q(x > -999), *q(y < 2019), *q(y >= 2019), *q(s >= .8), round(float(np.median(x)), 1)))
    print("신호(40점 이상)의 40거래일 초과수익(%)과 오차\n" + pd.DataFrame(o, columns=["배수", "건", "전체", "±", "13-18", "±", "19-26", "±", "80점 이상", "±", "중앙값"]).to_string(index=False))


if __name__ == "__main__": signals()
