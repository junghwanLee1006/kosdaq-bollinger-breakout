"""재무 지표나 장세를 함께 배운 모델을 지금의 3차 규칙으로 다시 견준다(2026-12-30). 2026-12-24에 학습해 둔 점수를 그대로 쓴다. 그때는 매주 종목을 바꾸는 예전 규칙으로 쟀다.
  재무 6개: 영업이익/시총, 순이익/시총, 자본/시총, 영업이익/자산, 영업이익 증가/시총, 자본/자산. DART 공시를 접수 다음 거래일부터 쓴다. 자료가 2015년 사업보고서부터라 2016년까지는 빈칸이다(financial-features 브랜치)
  장세 2개: 상승장인지, 많이 흔들리는 장인지. 주가지수로만 정한다(regime-model 브랜치)
실행: python compare.py idea_fin | python compare.py idea_fin all      계좌
      python research/idea_fin.py                                      코스닥 안의 순위 상관(20거래일)
기준(돌리기 전에 정했다): 순위 상관이 0.005 넘게 오르고, 계좌가 compare.py의 기준을 두 표 모두에서 채우면 채택을 이야기한다.
결과(2026-12-30, 자료는 2026-12-07까지): 셋 다 탈락. 종목 전체의 순위는 더 잘 맞히지만 우리가 사는 돌파 신호 안에서는 나아지지 않는다
  순위 상관(코스닥 전체, 2017년 뒤 지금과의 차이): 재무 +0.0057(t 2.1, 2022-26년은 0.142에서 0.154로), 장세 +0.0082(t 4.1), 평균 +0.0042(t 2.6)
  돌파 신호 안에서(2017년 뒤 차이): 재무 -0.007(t -1.0), 장세 -0.024(t -3.4), 평균 -0.003(t -0.8)
  계좌(2013-18/2019-26/2022-26, 30% 놓침): 지금 19.0/22.3/18.9 | 재무 16.8/20.6/16.9 | 장세 15.2/20.4/15.2 | 평균 18.4/20.8/17.6. 신호를 모두 봐도 순서가 비슷하다
  읽을 때: 지금의 모델 1~6번은 2019년 이후 연 2%p쯤 운이 좋은 쪽이라, 재무와 평균의 차이는 '나쁘다'보다 '나아지지 않는다'에 가깝다
  새 지표를 더할 때는 종목 전체의 순위 상관만 보지 말고 돌파 신호 안의 순위 상관을 함께 본다"""
import _root
import numpy as np
import pandas as pd

from build_cache import CACHE
from ml_account import ranks

HS, SET = (5, 10, 20), {"재무 6개": ("ml_fin",), "장세 2개": ("ml_regime",), "가격 모델과 재무 모델의 평균": (".", "ml_fin")}


def points(dirs): return lambda D: ranks([np.mean([np.load(CACHE / d / f"ml_score_{h}.npy") for d in dirs], 0) for h in HS], np.load(CACHE / "ml_tj.npy"), D.aclose.shape)


IDEAS = {n: dict(score=points(d)) for n, d in SET.items()}


def power():
    from engine import Data
    D = Data(); C = pd.DataFrame(D.aclose).ffill().to_numpy(); o, w = {}, {}; B = D.ma250 + 1.65 * D.sd250
    with np.errstate(all="ignore"): z = D.universe(min_value=3e8, min_price=1000) & D.kosdaq & (D.aclose > B) & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043)
    z[1:] &= (D.aclose <= B)[:-1]; z[:D.day("2013-01-10")] = False; z[-42:] = False; zt, zj = np.nonzero(z); fw = C[zt + 41, zj] / C[zt + 1, zj] - 1; q = pd.PeriodIndex(D.dates[zt], freq="Q")
    for n, f in ({"지금(가격만)": points((".",))} | {n: points(d) for n, d in SET.items()}).items():
        R = f(D); v = {}
        for s in range(D.day("2013-01-10"), D.T - 22, 5): x = C[s + 21] / C[s + 1] - 1; m = D.kosdaq[s] & np.isfinite(R[s]) & np.isfinite(x); v[D.dates[s]] = pd.Series(R[s, m]).corr(pd.Series(x[m]), method="spearman")
        o[n] = pd.Series(v); u = pd.DataFrame(dict(q=q, r=R[zt, zj], f=fw)).dropna(); w[n] = u.groupby("q")[["r", "f"]].corr("spearman").iloc[::2, 1].droplevel(1)          # 돌파 신호끼리, 분기마다
    d = pd.DataFrame(o)[["지금(가격만)", *SET]]; t = pd.DataFrame({p: d[a:b].mean() for p, (a, b) in {"전체": ("2013", "2026"), "13-16": ("2013", "2016"), "17-21": ("2017", "2021"), "22-26": ("2022", "2026")}.items()}).round(4); q = d.sub(d["지금(가격만)"], axis=0)["2017":].resample("QE").mean(); t["2017년 뒤 차이"] = q.mean().round(4); t["t값"] = (q.mean() / q.std() * len(q) ** .5).round(1); print(t.to_string())
    w = pd.DataFrame(w)[d.columns]; k = w.sub(w["지금(가격만)"], axis=0)["2017":]; print("\n돌파 신호 안에서 점수와 40거래일 수익률의 순위 상관(분기 평균)"); print(pd.DataFrame({"전체": w.mean(), "17-21": w["2017":"2021"].mean(), "22-26": w["2022":].mean(), "2017년 뒤 차이": k.mean(), "t값": k.mean() / k.std() * len(k) ** .5}).round(3).to_string())


if __name__ == "__main__": pd.set_option("display.width", 200); pd.set_option("display.unicode.east_asian_width", True); power()
