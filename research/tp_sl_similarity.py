"""손절로 끝난 거래끼리 닮았는가: 이웃 비교, 유형 분류, 예측 모델. 그리고 그 차이를 매수 조건으로 썼을 때의 계좌 성과.
2011-2018로 만들고 2019-2026에서 확인한다. tp_sl_compare.py를 먼저 실행해야 한다."""
import _root
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import exit_search as xs
from build_cache import CACHE
from tp_sl_compare import MARKET_F, SKIP, auc, within

FIN = ["순이익/시총", "영업이익/시총", "자본/시총", "매출/시총", "영업이익률", "ROE", "매출성장", "영업익성장", "부채비율"]


def norm_by(ref, x):
    """ref(2011-2018) 분포에서의 분위 -> 정규 점수. 결측은 0."""
    a = np.sort(ref[np.isfinite(ref)]); q = np.searchsorted(a, x, "right") / (len(a) + 1)
    return np.where(np.isfinite(x), norm.ppf(np.clip(q, .003, .997)), 0.)


def neighbors(Z, m, ref, q, k=50):
    """q의 각 거래에 대해 다른 달의 ref 거래 중 가장 비슷한 k개 번호."""
    R, out = Z[ref], []
    for a in np.array_split(q, max(1, len(q) // 500)):
        d = (Z[a] ** 2).sum(1)[:, None] + (R ** 2).sum(1) - 2 * Z[a] @ R.T
        d[m[a][:, None] == m[ref]] = np.inf
        out.append(ref[np.argpartition(d, k, axis=1)[:, :k]])
    return np.concatenate(out)


def init():
    xs.init(); xs._X = (xs._X.D, xs.entry_signal(xs._X.D), np.load(CACHE / "tp_sl_filters.npy", allow_pickle=True).item())


def account(a):
    name, tp, sl, slip = a
    D, sig, F = xs._X
    s = sig.copy(); t, j, keep = F["t"], F["j"], F[name]
    s[t[~keep], j[~keep]] = False
    X = xs.Trades(D, sig=s); ex = X.exits(tp=tp, sl=sl, slip=slip); e = np.stack([X.simulate(ex, seed=k, slip=slip) for k in range(16)])
    s0, b = D.day("2011-01-10"), D.day("2019-01-01"); r = dict(조건=name, 매도=f"+{tp:.0%}/-{sl:.0%}", 슬리피지=slip)
    for n, i, z in (("전", s0, b), ("후", b - 1, D.T), ("전체", s0, D.T)):
        q = xs.met(e[:, i - s0:z - s0]); r |= {f"{n}_{k}": q[k] for k in ("CAGR", "MDD")}
    k, ret = X.trade_returns(ex); post = X.t[k] >= b; return r | dict(거래=len(k), 전_승률=(ret[~post] > 0).mean() * 100, 후_승률=(ret[post] > 0).mean() * 100)


if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.unicode.east_asian_width", True); pd.set_option("display.max_columns", 30)
    sig = pd.read_parquet(CACHE / "signals.parquet").drop_duplicates(["t", "j"]).reset_index(drop=True)
    sig = sig[sig.kq & (sig["250일선이격"] < .27) & (sig["회전율(20일)"] < .043)].reset_index(drop=True)
    num = [c for c in sig.columns if c not in SKIP and pd.api.types.is_numeric_dtype(sig[c])]; stock = [c for c in num if c not in MARKET_F]
    F = dict(t=sig.t.to_numpy(), j=sig.j.to_numpy(), 원래=np.ones(len(sig), bool))
    for tag, tp in ((10, .10), (20, .20)):
        r = pd.read_pickle(CACHE / f"tp_sl_{tag}.pkl"); y, m, post = r.loss.to_numpy(), pd.factorize(r.month)[0], r.post.to_numpy(); a, b = np.flatnonzero(~post), np.flatnonzero(post); rng = np.random.default_rng(0)
        print(f"\n######## 익절 +{tag}% / 손절 -30%")
        price = [c for c in stock if c not in FIN]
        Z = np.column_stack([norm_by(r[c].to_numpy(float)[a], r[c].to_numpy(float)) for c in price])
        for n, ref, q in (("2011-18 안에서", a, a), ("2019-26 안에서", b, b), ("2019-26 거래를 2011-18 이웃으로", a, b)):
            ng = neighbors(Z, m, ref, q); s = y[ng].mean(1); d = s[y[q] == 1].mean() - s[y[q] == 0].mean(); null = []
            for _ in range(200):                                   # 달 안에서 결과를 섞은 귀무분포
                o = np.lexsort((rng.random(len(q)), m[q])); base = np.lexsort((np.arange(len(q)), m[q])); yy = np.empty(len(q)); yy[base] = y[q][o]; null.append(s[yy == 1].mean() - s[yy == 0].mean())
            print(f"[이웃] {n}: 비슷한 50개 중 손절 비율 = 손절 종목 {s[y[q]==1].mean()*100:.1f}% / 익절 종목 {s[y[q]==0].mean()*100:.1f}% (차이 {d*100:.1f}%p, 달 안에서 섞었을 때 {np.mean(null)*100:.1f}±{np.std(null)*100:.1f}%p)")
        km = KMeans(6, n_init=10, random_state=0).fit(Z[a]); L = km.predict(Z); rows = []
        for c in range(6):
            o = np.argsort(-np.abs(km.cluster_centers_[c]))[:6]
            rows.append(dict(유형=c + 1, 전_비중=(L[a] == c).mean() * 100, 후_비중=(L[b] == c).mean() * 100, 전_손절률=y[a][L[a] == c].mean() * 100, 후_손절률=y[b][L[b] == c].mean() * 100, 특징=" ".join(f"{price[i]}{'↑' if km.cluster_centers_[c][i] > 0 else '↓'}" for i in o)))
        print(pd.DataFrame(rows).round(1).to_string(index=False))
        A = np.column_stack([norm_by(r[c].to_numpy(float)[a], r[c].to_numpy(float)) for c in stock]); yr = r.month.str[:4].to_numpy()
        SA = np.column_stack([norm_by(r[c].to_numpy(float)[a], sig[c].to_numpy(float)) for c in stock])
        for n, mk in (("로지스틱", lambda: LogisticRegression(C=.02, max_iter=500)), ("부스팅", lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=.04, max_iter=120, min_samples_leaf=100, random_state=0))):
            M = mk().fit(A[a], y[a]); p = np.zeros(len(y)); p[b] = M.predict_proba(A[b])[:, 1]
            for g in np.unique(yr[a]): k = a[yr[a] == g]; p[k] = mk().fit(A[a[yr[a] != g]], y[a[yr[a] != g]]).predict_proba(A[k])[:, 1]
            w = [within(p[k], y[k], m[k]) for k in (a, b)]; q5 = [[round(v * 100) for v in pd.Series(y[k]).groupby(pd.qcut(p[k], 5, labels=False)).mean()] for k in (a, b)]
            print(f"[모델] {n}: AUC 전반(교차검증) {auc(p[a],y[a]):.3f} 후반 {auc(p[b],y[b]):.3f} | 같은 달 안 t값 {w[0][1]:.1f} / {w[1][1]:.1f} | 위험점수 5등분 손절률 전 {q5[0]} 후 {q5[1]}")
            if n == "로지스틱":
                co = M.coef_[0]; print("   계수 큰 지표:", ", ".join(f"{stock[i]} {co[i]:+.2f}" for i in np.argsort(-np.abs(co))[:8]))
                sp = M.predict_proba(SA)[:, 1]; F[f"모델 위험상위40% 제외({tag})"] = sp < np.quantile(M.predict_proba(A[a])[:, 1], .6)
        for c in ("거래대금(20일)", "시가총액", "120일변동성", "밴드폭(σ/250일선)"):
            cut = np.nanquantile(r[c][a], [.2, .4, .6, .8]); z = np.digitize(r[c], cut); print(f"[5등분] {c} 경계 {['%.3g' % v for v in cut]} 손절률 전 {[round(y[a][z[a]==i].mean()*100) for i in range(5)]} 후 {[round(y[b][z[b]==i].mean()*100) for i in range(5)]} | 평균수익% 전 {[round(r.ret[a][z[a]==i].mean()*100,1) for i in range(5)]} 후 {[round(r.ret[b][z[b]==i].mean()*100,1) for i in range(5)]}")
            if tag == 10:
                F[f"{c} 하위60%"] = (sig[c] < cut[2]).to_numpy()
    F["거래대금+변동성 하위60%"] = F["거래대금(20일) 하위60%"] & F["120일변동성 하위60%"]
    F["무작위 40% 제외"] = np.random.default_rng(1).random(len(sig)) < .6
    np.save(CACHE / "tp_sl_filters.npy", F, allow_pickle=True)
    print("\n남는 신호 비율", {k: round(float(np.mean(v)), 2) for k, v in F.items() if k not in "tj"})
    names = [k for k in F if k not in ("t", "j")]
    todo = [(n, tp, .3, .002) for n in names for tp in (.1, .2)] + [(n, tp, .3, .005) for n in ("원래", "거래대금(20일) 하위60%", "120일변동성 하위60%") for tp in (.1, .2)]
    with ProcessPoolExecutor(8, initializer=init) as ex:
        z = pd.DataFrame(ex.map(account, todo))
    z.round(3).to_csv("results_tp_sl_filters.csv", index=False, encoding="utf-8-sig"); print(z.round(1).to_string(index=False))
