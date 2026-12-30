"""시장마다 따로 배운 모델(2026-12-30). 코스피만으로 배운 모델로 코스피만, 코스닥만으로 배운 모델로 코스닥만 산다.
지금의 모델은 두 시장을 함께 배우고 점수도 두 시장을 한 줄로 세워 매긴다. 따로 배울 때는 다른 시장이 없는 것처럼 한다: 지표의 순위, 정답의 순위, 점수의 순위를 모두 그 시장 안에서 매긴다. 설정과 모델 수(6개), 배우는 표본 수(30만)는 같다.
실행: python research/own_model.py prep       시장마다 지표 순위표를 만든다(cache/ml_own)
      python research/own_model.py train      모델 504개(시장 2 × 해 14 × 예측 기간 3 × 6개). 오래 걸린다. 먼저 끝난 번호부터 저장하고, 있는 것은 건너뛴다
      python research/own_model.py power      점수의 예측력을 같은 종목들로 견준다
      python research/own_model.py share 12   왜 함께 배워도 되는가: 한 시장만 배운 모델을 다른 시장에 써 본다. 지표마다의 예측력도 두 시장에서 견준다(20일 모델 1번)
      python research/own_model.py quick 0 | quick 0.3   계좌 60개(신호를 모두 봄 | 30% 놓침)
견주는 것: 함께(지금) = 함께 배우고 한 줄로 세움 | 함께, 시장 안 순위 = 같은 모델인데 점수의 순위만 시장 안에서 매김 | 따로 = 그 시장만 배움
  가운데 것이 있어야 달라진 까닭이 배운 자료인지, 순위를 매기는 방법인지 가려진다. 40점 규칙과 교체 차이 20점이 순위로 정해져 있기 때문이다.
기준(돌리기 전에 정했다): 따로 배운 모델이 지금보다 순위 상관이 0.005 넘게 높고(ml_settings.py와 같은 기준), 계좌가 compare.py의 기준을 두 표 모두에서 채우면 바꾸자고 한다.
결과(2026-12-30, 자료는 2026-12-07까지): 둘 다 탈락. 두 시장을 함께 배운 지금의 모델을 그대로 쓴다. 학습 코드가 원래와 같은 점수를 내는 것을 확인했다(2020년 20일 1번, 차이 0)
  power: 순위 상관이 코스피 0.0979(함께 0.1013, 차이의 t -2.2), 코스닥 0.1305(함께 0.1316, t -1.7)로 조금 낮다. 코스피는 모델 하나씩 견줘도 따로 배운 여섯 개가 모두 함께 배운 여섯 개보다 낮다
  quick: 연 수익률(2013-18/2019-26/2022-26, 30% 놓침)
           코스닥  함께 19.0/22.3/18.9 | 함께, 시장 안 순위 18.7/21.9/18.2 | 따로 17.2/20.1/14.5
           코스피  함께 8.7/6.2/3.2 | 함께, 시장 안 순위 9.6/6.0/2.4 | 따로 9.5/4.9/2.7 | 따로, z 1.3 7.6/9.3/7.4 | 따로, z 1.15 5.3/9.1/8.0
         신호를 모두 봐도 순서가 같다(코스닥 따로 17.9/23.7/17.7, 함께 21.1/25.5/21.9). 순위를 시장 안에서 매기는 것만으로는 거의 달라지지 않는다
  share: 함께 배워도 되는 까닭은 두 시장에서 통하는 규칙이 거의 같기 때문이다(20일 모델 1번의 순위 상관)
           코스닥 종목을 맡겼을 때 코스피만 배운 모델 0.124, 코스닥만 배운 모델 0.136, 함께 배운 모델 0.138. 코스닥을 한 번도 보지 않아도 91%를 맞힌다. 2022-26년은 0.143/0.147/0.146이다
           지표 37개의 순위 상관을 두 시장에서 견주면 상관이 0.92이고 35개의 부호가 같다. 다른 것은 거래대금(-0.095 대 코스피 -0.039)과 비유동성(0.050 대 0.004)이다
           시장 구분을 거꾸로 넣어도 점수가 그대로다(상관 0.995 넘음). 모델은 시장 구분을 거의 쓰지 않는다
           배우는 줄 수는 어느 쪽이나 30만으로 같으므로, 함께 배운 쪽이 조금 나은 것은 줄 수 때문이 아니다. 더 다양한 종목을 보기 때문일 수 있지만 확인하지 않았다
  읽을 때: 지금의 모델 1~6번은 2019년 이후 연 2%p쯤 운이 좋은 쪽이다. 그래서 코스닥의 차이는 '따로 배우면 나쁘다'가 아니라 '나아지지 않는다'로 읽는다. 코스피는 어느 쪽도 지수(2019-26년 연 12.8%)에 못 미친다
  cache/ml_own에는 점수만 남겼다. 지표 순위표(X_*.npy)는 prep으로 14초면 다시 만든다"""
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

import _root
from build_cache import CACHE

OWN, HS, SEEDS, MK = CACHE / "ml_own", (5, 10, 20), range(1, 7), {"코스피": 0, "코스닥": 1}
ld = lambda n: np.load(CACHE / f"ml_{n}.npy", mmap_mode="r")


def prep():
    OWN.mkdir(exist_ok=True); X = ld("X"); t = np.asarray(ld("tj")[:, 0]); kq = np.asarray(X[:, -1])
    for m, v in MK.items():
        i = np.flatnonzero(kq == v); A = np.asarray(X[i, :-1]); B = np.empty_like(A)
        def put(c): B[:, c] = pd.Series(A[:, c]).groupby(t[i]).rank(pct=True).to_numpy(np.float32)
        with ThreadPoolExecutor(6) as ex: list(ex.map(put, range(A.shape[1])))
        np.save(OWN / f"X_{v}.npy", B); np.save(OWN / f"i_{v}.npy", i); print(m, B.shape, flush=True)


def fit(a): m, X, b = learn(a); return m.predict(np.asarray(X[slice(*b)])).astype(np.float32)


def learn(a):
    """short_ml.learn과 같은 방법으로 배운다. 반환: 모델, 지표, 그 해의 줄 범위. v가 None이면 두 시장을 함께(저장된 점수와 같은지 보는 용도)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    v, y, h, seed = a; i = None if v is None else np.load(OWN / f"i_{v}.npy"); X = ld("X") if v is None else np.load(OWN / f"X_{v}.npy", mmap_mode="r"); g = lambda n: np.asarray(ld(n)) if i is None else np.asarray(ld(n))[i]
    t = np.asarray(ld("tj")[:, 0]); t = t if i is None else t[i]; yb = ld("ybeg"); cut = yb[y - 2011]; a0, a1 = np.searchsorted(t, [yb[0], cut - h - 2]); b0, b1 = np.searchsorted(t, yb[y - 2011:y - 2009])
    r = np.where(g(f"end_{h}")[a0:a1] < cut, g(f"ret_{h}")[a0:a1], np.nan); z = pd.Series(r).groupby(t[a0:a1]).rank(pct=True).to_numpy(np.float32); q = np.random.default_rng(y + 1000 * seed); k = np.flatnonzero(np.isfinite(z)); k = np.sort(q.choice(k, min(len(k), 300_000), replace=False))
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=1000, l2_regularization=10., random_state=0).fit(np.asarray(X[a0 + k]), z[k] - .5), X, (b0, b1)


def train(workers=11):
    t0 = time.time(); yb = np.asarray(ld("ybeg")); T = np.asarray(ld("tj")[:, 0]); years = range(2013, 2011 + len(yb) - 1); t = {v: T[np.load(OWN / f"i_{v}.npy")] for v in MK.values()}
    with ProcessPoolExecutor(int(workers)) as ex:
        c = ex.submit(fit, (None, 2020, 20, 1)); job = {(v, h, s): {y: ex.submit(fit, (v, y, h, s)) for y in years} for s in SEEDS for v in MK.values() for h in HS if not (OWN / f"s_{v}_{h}{s:03d}.npy").exists()}
        print("두 시장을 함께 배운 2020년 20일 1번 모델과 저장된 점수의 차이", float(np.abs(c.result() - ld("score_20001")[slice(*np.searchsorted(T, yb[2020 - 2011:2020 - 2009]))]).max()), flush=True)
        for (v, h, s), w in job.items():
            p = np.full(len(t[v]), np.nan, np.float32)
            for y, r in w.items(): p[slice(*np.searchsorted(t[v], yb[y - 2011:y - 2009]))] = r.result()
            np.save(OWN / f"s_{v}_{h}{s:03d}.npy", p); print(f"{'코스닥' if v else '코스피'} {h}일 {s}번 {time.time() - t0:.0f}초", flush=True)


# ---------------------------------------------------------------- 견주기
KIND, _X = ("함께(지금)", "함께, 시장 안 순위", "따로"), {}


def points(D, v, kind, seeds=SEEDS):
    """[날짜, 종목] 점수(0~1, 1이 가장 좋음). 함께(지금)만 다른 시장 종목까지 한 줄로 세운다."""
    from ml_account import ranks
    i = np.load(OWN / f"i_{v}.npy"); tj = np.asarray(ld("tj")); a = [np.mean([np.load(OWN / f"s_{v}_{h}{s:03d}.npy") if kind == "따로" else np.load(CACHE / f"ml_score_{h}{s:03d}.npy") for s in seeds], 0) for h in HS]
    return ranks(a, tj, D.aclose.shape) if kind == KIND[0] else ranks(a if kind == "따로" else [x[i] for x in a], tj[i], D.aclose.shape)


def test(a):
    """점수 하나의 날마다의 순위 상관과 위아래 10%의 초과수익. 다섯 거래일마다 잰다."""
    v, kind, seeds = a; D = _X["D"]; R = points(D, v, kind, seeds); C, o = _X["C"], []; k = D.kosdaq if v else ~D.kosdaq
    for s in range(D.day("2013-01-10"), D.T - 22, 5):
        x = C[s + 21] / C[s + 1] - 1; m = k[s] & np.isfinite(R[s]) & np.isfinite(x); r, y = R[s, m], x[m]; q = pd.Series(r).rank(pct=True).to_numpy(); o.append((s, np.corrcoef(q, pd.Series(y).rank())[0, 1], (y[q > .9].mean() - y.mean()) * 100, (y[q <= .1].mean() - y.mean()) * 100))
    z = _X["Z"] & k; t, j = np.nonzero(z); w = np.isfinite(R[t, j]); t, j = t[w], j[w]; f = (C[np.minimum(t + 41, D.T - 1), j] / C[t + 1, j] - 1) * 100; ok = np.isfinite(f) & (t + 41 < D.T); d = pd.DataFrame(dict(t=t, r=R[t, j], f=f))[ok]; d["x"] = d.f - _X["g"][v][d.t]; d["q"] = pd.qcut(d.r, 3, labels=["낮음", "가운데", "높음"])
    return v, kind, seeds, pd.DataFrame(o, columns=["t", "상관", "위", "아래"]), d.groupby("q", observed=True).x.mean()


def ready():
    import final_strategy3 as F
    D = F.Data(); C = pd.DataFrame(D.aclose).ffill().to_numpy(); ok = D.universe(min_value=3e8, min_price=1000); B = D.ma250 + 1.65 * D.sd250
    with np.errstate(all="ignore"): Z = ok & (D.aclose > B) & (D.aclose / D.ma250 - 1 < .27) & (D.val20 / D.mcap < .043)
    Z[1:] &= (D.aclose <= B)[:-1]; Z[:D.day("2013-01-10")] = False; Z[-2:] = False; warnings.simplefilter("ignore"); f = np.full(C.shape, np.nan); f[:-41] = C[41:] / C[1:-40] - 1; _X.update(D=D, C=C, Z=Z, g={v: np.nanmean(np.where(ok & (D.kosdaq if v else ~D.kosdaq), f, np.nan), 1) * 100 for v in (0, 1)})


def power(n=6, workers=6):
    S = tuple(SEEDS)[:int(n)]; J = [(v, k, S) for v in (0, 1) for k in KIND] + [(v, k, (s,)) for v in (0, 1) for k in KIND[1:] for s in S]
    with ProcessPoolExecutor(int(workers), initializer=ready) as ex: res = list(ex.map(test, J))
    import final_strategy3 as F
    dt = F.Data().dates; P = {"전체": ("2013", "2026"), "13-18": ("2013", "2018"), "19-26": ("2019", "2026"), "22-26": ("2022", "2026")}; full = {(v, k): (d.set_index(dt[d.t]), q) for v, k, s, d, q in res if len(s) == len(S)}; rows = []
    for (v, k), (d, q) in full.items():
        e = dict(시장="코스닥" if v else "코스피", 모델=k, **{f"상관 {p}": round(d.상관[a:b].mean(), 4) for p, (a, b) in P.items()}); g = (d.상관 - full[v, KIND[0]][0].상관).resample("QE").mean(); e["지금과의 차이"] = round((d.상관 - full[v, KIND[0]][0].상관).mean(), 4); e["t값"] = round(g.mean() / (g.std() / len(g) ** .5), 1) if g.std() > 0 else np.nan
        rows.append(e | {"위 10%": round(d.위.mean(), 2), "아래 10%": round(d.아래.mean(), 2), "위 10% 22-26": round(d.위["2022":].mean(), 2)} | {f"신호 {n}": round(x, 1) for n, x in q.items()})
    print("순위 상관과 초과수익(20거래일, 같은 시장 안). '신호'는 매수 신호를 점수로 셋으로 나눈 40거래일 초과수익(%)"); print(pd.DataFrame(rows).to_string(index=False))
    if len(S) > 1: print("모델 하나씩의 상관", {f"{'코스닥' if v else '코스피'} {k}": [round(d.상관.mean(), 4) for a, b, s, d, _ in res if (a, b) == (v, k) and len(s) == 1] for v in (0, 1) for k in KIND[1:]})


def ic(p, y, t):
    """날마다의 순위 상관을 평균한 값."""
    d = pd.DataFrame(dict(t=t, p=p, y=y)).dropna(); g = d.groupby("t"); d["p"], d["y"] = g.p.rank(), g.y.rank(); return d.groupby("t")[["p", "y"]].corr().iloc[::2, 1].droplevel(1)


def rows(v): i = np.load(OWN / f"i_{v}.npy"); t = np.asarray(ld("tj")[:, 0])[i]; return i, t, np.asarray(ld("ret_20"))[i]


def cross(y):
    """y년 앞까지 한 시장만 배운 모델로 두 시장의 y년을 매기고, 함께 배운 모델에는 시장 구분을 거꾸로도 넣어 본다. 다섯 거래일마다 잰다."""
    import joblib
    o, yb, W = [], ld("ybeg"), {}
    for v in (0, 1): i, t, r = rows(v); b = slice(*np.searchsorted(t, yb[y - 2011:y - 2009])); k = np.arange(b.start, b.stop)[t[b] % 5 == 0]; W[v] = i[k], t[k], r[k], k
    J = joblib.load(CACHE / "ml_models" / f"20001_{y}.joblib"); J = J["model"] if isinstance(J, dict) else J
    for v in (0, 1):
        m, X, b = learn((v, y, 20, 1)); same = np.abs(m.predict(np.asarray(X[b[0]:b[0] + 2000])) - np.load(OWN / f"s_{v}_20001.npy")[b[0]:b[0] + 2000]).max()
        for w in (0, 1): i, t, r, k = W[w]; o += [(v, w, a, x, same) for a, x in ic(m.predict(np.asarray(np.load(OWN / f"X_{w}.npy", mmap_mode="r")[k])), r, t).items()]
        i, t, r, k = W[v]; A = np.asarray(ld("X")[i]); p = J.predict(A); A[:, -1] = 1 - A[:, -1]; q = J.predict(A); o += [("함께", v, a, x, 0) for a, x in ic(p, r, t).items()] + [("함께, 시장 구분을 거꾸로", v, a, x, 0) for a, x in ic(q, r, t).items()] + [("거꾸로 넣은 점수와의 상관", v, a, x, 0) for a, x in ic(p, q, t).items()]
    return o


def factor(c):
    """지표 하나의 날마다의 순위 상관을 시장마다 평균한다. 스무 거래일마다 잰다."""
    o = []
    for v in (0, 1): i, t, r = rows(v); k = (t % 20 == 0) & (t >= ld("ybeg")[2]); o.append(ic(np.asarray(np.load(OWN / f"X_{v}.npy", mmap_mode="r")[:, c])[k], r[k], t[k]).mean())
    return o


def share(workers=12):
    if not (OWN / "X_0.npy").exists(): prep()
    n = pd.read_csv(CACHE / "ml_names.csv").iloc[:, 0].tolist()[:37]
    with ProcessPoolExecutor(int(workers)) as ex: a = ex.map(cross, range(2013, 2027)); b = ex.map(factor, range(37)); d = pd.DataFrame([x for o in a for x in o], columns=["배운", "쓴", "t", "x", "차이"]); f = pd.DataFrame(list(b), n, ["코스피", "코스닥"])
    m = {0: "코스피", 1: "코스닥"}; print("다시 배운 모델과 저장된 점수의 차이", d.차이.max()); y = np.asarray(ld("ybeg")); d["때"] = np.where(d.t >= y[2022 - 2011], "22-26", np.where(d.t >= y[2019 - 2011], "19-21", "13-18")); g = lambda q: q.groupby(["배운", "쓴"], sort=False).x.mean().unstack("쓴"); e = pd.concat({"전체": g(d), **{k: g(q) for k, q in d.groupby("때")}}, axis=1).rename(index=m, columns=m); print("\n20일 순위 상관. 줄: 배운 시장, 칸: 점수를 매긴 시장"); print(e.round(3).to_string())
    print("\n지표 37개의 순위 상관을 두 시장에서 견줌. 상관", round(f.코스피.corr(f.코스닥), 2), "| 부호가 같은 지표", int((np.sign(f.코스피) == np.sign(f.코스닥)).sum())); print(f.reindex(f.코스닥.abs().sort_values(ascending=False).index).round(3).T.to_string())


CASE = [(1, k, 1.65) for k in KIND] + [(0, k, 1.65) for k in KIND] + [(0, "따로", 1.3), (0, "따로", 1.15)]
def label(c): v, k, z = c; return f"{'코스닥' if v else '코스피'} {k}" + (f", z {z:g}" if z != 1.65 else "")


def job(a):
    import compare as K
    import kospi_line as L
    import kospi_only as O
    c, per, seeds, tag = a
    if _X.get("m") != c[0]:                                             # 신호를 고를 때 보는 시장을 바꾼다. 한 번 추린 신호는 시장마다 둔다
        K.signals, low = L.picks, _X.setdefault("low", {}); low[_X.get("m")] = K._G.pop("low", None); K._G["D"].kosdaq = O._X["kq"] if c[0] else ~O._X["kq"]; _X["m"] = c[0]
        if low.get(c[0]): K._G["low"] = low[c[0]]
    K._G["ideas"][K.BASE], K._G["tags"] = dict(z=c[2]), {K.BASE: tag}; o = []
    for k in seeds: e, r = K.run(K.BASE, per, k); q = K.stats(e); o.append({"시장": label(c), "기간": per, "계좌": k, "연수익": q["CAGR"], "최대하락": q["MDD"], "샤프": q["Sharpe"], "주당매수": len(r) / len(e) * 5})
    return o


def quick(skip="0.3", n=6, workers=6, seats=60):
    import compare as K
    import kospi_only as O
    os.environ["COMPARE_SKIP"] = skip; D, base = O.setup(); S = tuple(SEEDS)[:int(n)]; tag = {(v, k): f"tmp{os.getpid()}_{v}{i}" for v in (0, 1) for i, k in enumerate(KIND)}
    try:
        with ThreadPoolExecutor(3) as th: list(th.map(lambda x: K.put(points(D, *x[0], S), x[1]), tag.items()))
        with O.pool(base, int(workers)) as ex: d = pd.DataFrame([x for o in ex.map(job, [(c, p, s, tag[c[:2]]) for c in CASE for p in K.PS for s in K.parts(int(seats))]) for x in o])
        print(f"[모델 {len(S)}개, 계좌 {seats}개, 신호를 {'모두 봄' if skip == '0' else '30% 놓침'}]\n" + O.wide(d)); f = lambda b: {m: K.verdict(d.rename(columns={"시장": "규칙"}).replace({"규칙": {b: K.BASE}}), m) for m in d.시장.unique() if m != b and m[:3] == b[:3]}; print("판정", f(label(CASE[0])) | f(label(CASE[3])))
    finally: K._G.clear(); [f.unlink(missing_ok=True) for f in CACHE.glob(f"compare_tmp{os.getpid()}_*.npy")]


if __name__ == "__main__": pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); globals()[sys.argv[1]](*sys.argv[2:])
