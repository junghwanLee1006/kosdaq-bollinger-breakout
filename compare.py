"""새 아이디어를 3차 버전과 비교하는 공용 코드. 아이디어 파일(예: idea_example.py)에 바뀌는 규칙만 적는다.
  python compare.py idea_example            빠른 비교(계좌 60개, 아이디어 4개에 약 30초): 기간별 수익률과 하락, 판정
  python compare.py idea_example full 이름  자세한 검사(계좌 200개, 아이디어 하나에 약 1분, 이름은 여럿도 되고 빼면 전부): 크게 번 종목을 뺀 결과, 우연일 확률, 연도별 수익률. research/results에 저장
  뒤에 all을 붙이면                          신호를 모두 보는 계좌로 비교한다(주문 목록 프로그램을 쓰면 이쪽에 가깝다). 붙이지 않으면 신호의 30%를 놓치는 계좌다. full과 함께 쓰면 결과 파일 이름에 _all이 붙는다
두 비교 모두 규칙의 숫자를 조금씩 흔든 계좌(final_strategy3.py shake와 같은 숫자)를 쓰고, 같은 번호의 3차 계좌와 짝지어 견준다. 기간은 2026-12-07까지로 고정이라 그 뒤의 자료는 쓰지 않는다.

아이디어 파일에는 IDEAS = {이름: dict(바꿀 것)}을 둔다. 적지 않은 것은 3차 그대로다. 함수는 모두 그날 종가까지의 자료만 써야 한다.
  signal=dict(k=, gap=, turn=)     상단선 배수(1.65), 250일선 이격(.27), 회전율(.043)
  signal=함수(D)                   [날짜, 종목] 참/거짓 행렬로 매수 신호를 통째로 바꾼다
  keep=함수(D, t, j, r)            신호 가운데 살 것만 참. t: 신호일, j: 종목, r: 점수(0~1)
  rank=함수(D, t, j, r)            신호의 점수를 바꾼다
  leave=함수(D, t, j, p)           저녁마다 보유 종목을 보고 참이면 다음 날 종가에 판다. p: 매수가 px, 산 날 t
  fail=                            거짓이면 250일선 아래로 내려간 보유 종목도 다른 종목과 똑같이 20점 차이가 나야 바꾼다(2026-12-30 이전의 규칙)
  mark=함수(D, t, j, p, h)         바꿀 종목을 고를 때 보유 종목의 점수 h를 고친다. nan이면 바꾸지 않는다. p는 leave와 같다
  score=함수(D)                    [날짜, 종목] 모델 점수를 통째로 바꾼다(신호와 보유 종목 모두)
  swap=, gap=, slots=, slip=, floor=, smooth=, skip=   교체 점수 차이, 시가 갭(3차에는 없다. 0.03이면 3% 넘게 뜬 종목을 사지 않는다), 종목 수, 슬리피지, 최소 주가, 점수 평균 일수, 놓치는 신호 비율
  spare=, early=                   그날 판 돈을 쓰지 않도록 현금으로 남길 자리 수, 마감 직전에 팔아 종가보다 불리하게 받는 비율
  dry=                             점수가 이만큼의 거래일 내내 없으면 판다(5, 흔들 때는 3~7). None이면 팔지 않는다(2026-12-30 이전의 규칙)
  low=                             점수가 이보다 낮은 신호는 사지 않는다(0.4, 흔들 때는 0.3~0.5). 0이면 모두 산다(2026-12-30 이전의 규칙)
  cancel=                          참이면 살 현금이 모자랄 때 약한 종목도 팔지 않는다(2026-12-30 이전의 규칙)"""
import importlib
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import final_strategy3 as F
from build_cache import CACHE, TRIALS
from engine import stats
from final2_doc_data import band, boot, model, stop, take, trail                          # 매도 함수는 아이디어 파일에서 가져다 쓴다
from final_strategy import MIN_PRICE, MIN_VALUE

warnings.filterwarnings("ignore"); sys.path.append(str(TRIALS.parent))                  # 아이디어 파일은 research에 두어도 된다
BASE, PS, DAYS, WORKERS = "3차", ("2013-18", "2019-26", "2022-26"), (3, 5, 10), min(12, max(1, (os.cpu_count() or 2) - 3))
_G = {}


def files(tag): return {d: CACHE / f"compare_{tag}_{d}.npy" for d in (0, *DAYS)}


def put(R, tag, days=DAYS):
    """날마다의 점수(0)와 보유 종목에 쓸 며칠 평균."""
    np.save(files(tag)[0], R.astype(np.float32)); Z = pd.DataFrame(np.where(np.isfinite(R).any(1)[:, None], np.nan_to_num(R, nan=.5), np.nan))
    for d in days: np.save(CACHE / f"compare_{tag}_{d}.npy", Z.rolling(d, min_periods=1).mean().to_numpy(np.float32))


def ready(D, ideas):
    """3차 점수는 한 번 계산해 두고 다시 쓴다. 모델 점수나 시세가 바뀌면 새로 만든다. 반환: 아이디어마다 쓸 점수의 꼬리표."""
    key = "base" + format(abs(hash(tuple((CACHE / f).stat().st_mtime_ns for f in ("ml_score_5.npy", "ml_score_10.npy", "ml_score_20.npy", "ml_tj.npy", "m_aclose.npy")))), "x")
    if not all(f.exists() for f in files(key).values()): [f.unlink() for f in CACHE.glob("compare_base*.npy")]; put(model(D), key)
    tags = {n: key for n in ideas}
    for i, (n, x) in enumerate(ideas.items()):
        if "score" in x or x.get("smooth", 5) not in DAYS: tags[n] = f"tmp{os.getpid()}_{i}"; put(x["score"](D) if "score" in x else np.load(files(key)[0]), tags[n], {*DAYS, x.get("smooth", 5)})
    return tags


def init(module, tags): _G.update(D=F.Data(), tags=tags, ideas={BASE: {}} | importlib.import_module(module).IDEAS)
def load(tag, d): return _G.setdefault((tag, d), np.load(CACHE / f"compare_{tag}_{d}.npy", mmap_mode="r"))


def signals(name, k, gap, turn):
    """매수 신호(신호일, 종목). 넓은 조건으로 한 번 추려 두고 거기서만 고른다. 숫자가 같으면 final2_doc_data.picks와 같다."""
    D, x = _G["D"], _G["ideas"][name].get("signal")
    if callable(x): return _G.setdefault(("signal", name), np.nonzero(x(D)))
    if "wide" not in _G:
        C, A, B = D.aclose, D.ma250, D.sd250
        with np.errstate(all="ignore"): w = D.universe(min_value=MIN_VALUE, min_price=MIN_PRICE) & D.kosdaq & (C > A + .8 * B); w[0] = False; w[1:] &= C[:-1] <= A[:-1] + 3 * B[:-1]
        t, j = np.nonzero(w); _G["wide"] = t, j, C[t, j], A[t, j], B[t, j], C[t - 1, j], A[t - 1, j], B[t - 1, j], D.val20[t, j] / D.mcap[t, j]
    assert .8 <= k <= 3, "상단선 배수는 0.8~3만 된다. 더 넓히려면 signal=함수(D)를 쓴다"
    t, j, c, a, b, c0, a0, b0, v = _G["wide"]; w = (c > a + k * b) & (c0 <= a0 + k * b0) & (c / a - 1 < gap) & (v < turn); return t[w], j[w]


def run(name, per, k, drop=None):
    """계좌 하나. 흔드는 숫자는 계좌 번호로 정해지고, 아이디어가 정한 숫자는 흔들지 않는다."""
    D, x, tag = _G["D"], _G["ideas"][name], _G["tags"][name]; g = np.random.default_rng(10 ** 5 + k); s = dict(k=g.uniform(1.5, 1.8), gap=g.uniform(.24, .30), turn=g.uniform(.038, .048)); w = F.spread(k, int(g.integers(35, 46))); kw = dict(swap=(g.uniform(.02, .05), g.uniform(.1, .3))[1]); d = int(g.choice(DAYS)); kw["dry"], kw["low"] = int(g.integers(3, 8)), g.uniform(.3, .5)
    t, j = signals(name, **(s | (x["signal"] if isinstance(x.get("signal"), dict) else {}))); R = load(tag, 0); r = np.where(np.isfinite(R).any(1)[t], np.nan_to_num(R[t, j], nan=.5), np.nan); ok = np.random.default_rng(k).random(len(t)) >= x.get("skip", float(os.environ.get("COMPARE_SKIP", .3)))
    if "keep" in x: ok &= x["keep"](D, t, j, r)
    if "rank" in x: r = x["rank"](D, t, j, r)
    if drop: ok &= ~np.isin(j, drop)
    return F.account(D, (t[ok], j[ok], r[ok]), load(tag, x.get("smooth", d)), *F.PERIODS[per], seed=k, warm=w, **kw | {a: x[a] for a in ("swap", "gap", "slots", "slip", "floor", "leave", "spare", "early", "cancel", "dry", "low", "fail", "mark") if a in x})[:2]


def job(a):
    name, per, seeds, drop, lab = a; o = []
    for k in seeds: e, r = run(name, per, k, drop); q = stats(e); o.append(dict(규칙=name + lab, 기간=per, 계좌=k, 연수익=q["CAGR"], 최대하락=q["MDD"], 샤프=q["Sharpe"], 주당매수=len(r) / (len(e) / 5)))
    return o


def gains(a): name, per, seeds = a; return name, per, pd.concat([r.assign(g=r.px_out / r.px_in - 1) for r in (run(name, per, k)[1] for k in seeds)]).groupby("j").g.sum()
def curve(a): name, seeds = a; return name, np.array([run(name, "전체", k)[0].to_numpy() for k in seeds])
def parts(n): return [range(s, min(s + 10, n)) for s in range(0, n, 10)]
def frame(ex, J): return pd.DataFrame([x for o in ex.map(job, J) for x in o])


def verdict(d, name):
    """빠른 비교의 판정. 수익: 두 기간 이상 1%p 넘게 낫고 0.5%p 넘게 나쁜 기간이 없다. 위험: 최대 하락이 모든 기간 줄고 한 기간은 5%p 넘게 줄면서, 수익률이 1%p 넘게 나쁜 기간이 없다."""
    w = d.pivot_table(index="계좌", columns=["규칙", "기간"], values=["연수익", "최대하락"]); r, m = (np.array([(w[c, name, p] - w[c, BASE, p]).mean() for p in PS]) for c in ("연수익", "최대하락"))
    return "자세히 볼 만함(수익)" if (r > 1).sum() >= 2 and (r > -.5).all() else "자세히 볼 만함(위험)" if (m > 0).all() and (m > 5).any() and (r > -1).all() else "탈락"


def show(d, names):
    t = d.groupby(["규칙", "기간"], sort=False)[["연수익", "최대하락", "주당매수"]].mean().unstack("기간").reindex(names); o = pd.DataFrame({f"{c} {p}": t[c, p].round(1) for c in ("연수익", "최대하락") for p in PS}); o["주당매수"] = t["주당매수"].mean(axis=1).round(1); return o


def main(module, full=False, only=(), tail=""):
    I = importlib.import_module(module).IDEAS; names = list(only) or list(I); assert all(n in I for n in names) and BASE not in I, f"아이디어 이름: {list(I)}"; D = F.Data(); ideas = {BASE: {}} | {n: I[n] for n in names}; tags = ready(D, ideas); n = 200 if full else 60
    try:
        with ProcessPoolExecutor(WORKERS, initializer=init, initargs=(module, tags)) as ex:
            d = frame(ex, [(x, p, s, None, "") for x in ideas for p in PS for s in parts(n)]); o = show(d, list(ideas)); w = d.pivot_table(index="계좌", columns=["규칙", "기간"], values="연수익")
            o["나은 계좌%"] = ["" if x == BASE else "/".join(f"{(w[x, p] > w[BASE, p]).mean() * 100:.0f}" for p in PS) for x in ideas]; o["판정"] = ["" if x == BASE else verdict(d, x) for x in ideas]; print(o.to_string())
            if not full: return
            T = {}
            for x, p, g in ex.map(gains, [(x, p, s) for x in ideas for p in PS for s in parts(100)]): T[x, p] = T.get((x, p), pd.Series(dtype=float)).add(g, fill_value=0)
            T = {k: g.sort_values(ascending=False).index[:3].astype(int).tolist() for k, g in T.items()}; e = frame(ex, [(x, p, s, T[x, p][:c], f", 상위 {c}종목 뺌") for c in (1, 3) for x in ideas for p in PS for s in parts(100)]); q = show(e, [f"{x}, 상위 {c}종목 뺌" for c in (1, 3) for x in ideas]); print("\n크게 번 종목을 뺀 결과(규칙마다 자기 상위 종목)"); print(q.to_string())
            E = {}
            for x, c in ex.map(curve, [(x, s) for x in ideas for s in parts(100)]): E.setdefault(x, []).append(c)
        i = D.dates[D.day(F.PERIODS["전체"][0]):D.day(F.PERIODS["전체"][1], "right")]; E = {x: np.vstack(c) for x, c in E.items()}; m = {x: np.log(pd.Series(c.mean(0), i).resample("ME").last()).diff().dropna() for x, c in E.items()}
        print("\n3차보다 실제로는 낫지 않을 확률(%)"); print(pd.DataFrame({x: {y + "년부터": boot((m[x] - m[BASE])[y:])[3] * 100 for y in ("2013", "2019", "2022")} for x in names}).T.round(0).astype(int).to_string())
        f = lambda e: (lambda y: (y / y.shift(1).fillna(e.iloc[0]) - 1) * 100)(e.resample("YE").last()); y = pd.DataFrame({x: f(pd.DataFrame(c.T, i)).mean(axis=1) for x, c in E.items()} | {b: f(D.index[a].ffill().reindex(i)) for a, b in (("KOSDAQ", "코스닥"), ("KOSPI", "코스피"))}); y.index = y.index.year; print("\n연도별 수익률"); print(y.round(1).to_string())
        pd.concat([o, q]).to_csv(TRIALS / f"results_{module}{tail}.csv", encoding="utf-8-sig"); y.round(2).to_csv(TRIALS / f"results_{module}{tail}_years.csv", encoding="utf-8-sig")
    finally:
        _G.clear(); [f.unlink(missing_ok=True) for f in CACHE.glob(f"compare_tmp{os.getpid()}_*.npy")]


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.unicode.east_asian_width", True); a = [x for x in sys.argv[1:] if x != "all"]; every = "all" in sys.argv[1:]
    if every: os.environ["COMPARE_SKIP"] = "0"                                             # 작업 프로세스가 물려받는다
    main(a[0].removesuffix(".py"), "full" in a[1:2], a[2:], "_all" if every else "")
