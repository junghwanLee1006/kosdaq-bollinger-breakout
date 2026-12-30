"""종목 고르기가 아니라 운용 과정에서 새는 곳을 찾는다(2026-12-30, 세 번째 약점 찾기). 규칙은 바꾸지 않고 잰다.
  start:  새로 시작한 계좌는 자리를 채우느라 처음 몇 달이 불리한가. 같은 날 이미 굴러가던 계좌와 견준다
  absent: 주문을 못 넣은 날이 있으면 얼마나 손해인가. 그날의 매수, 교체, 매도를 모두 거르고 저녁에 다시 판단한다
  again:  팔았던 종목을 금방 다시 사는 일이 헛수고인가
  vol:    많이 흔들리는 종목을 덜 사면(60일 변동성에 반비례, 0.5~1.5배) 나은가
  small:  현금이 모자라 정한 금액보다 덜 산 종목이 한 자리를 오래 차지하는가
  late:   주문을 거른 날의 신호를 다음 날까지 살려 두면(하루 늦게 산다) 손해가 줄어드는가
  rule:   고치는 규칙 후보를 계좌로 견준다. 변동성에 따른 금액(vol), 덜 살 바에는 사지 않기, 판 종목을 얼마 동안 다시 사지 않기
실행: python research/weak_run.py start | absent | again | small   (동시에 돌려도 된다)
      python research/weak_run.py rule 0 | rule 0.3 | late 0 | late 0.3   (신호를 모두 봄 | 30% 놓침)
고칠 기준(돌리기 전에 정했다)
  start:  새 계좌의 첫 60거래일이 굴러가던 계좌보다 뚜렷하게(오차의 2배 넘게) 1%p 이상 못하면 시작하는 방법을 따로 찾는다
  absent: 고칠 것이 아니라 알아 둘 것이다. 열흘에 하루를 걸러 연 2%p 넘게 나빠지면 거른 날의 신호를 다음 날까지 살려 두는 방법을 시험한다
  again:  다시 산 거래의 20일 초과수익이 다른 매수보다 뚜렷하게 1%p 이상 못하면 며칠 동안 다시 사지 않는 규칙을 시험한다
          (6~20일 만에 다시 산 거래만 0.2%로 나빠서, 20일 안에는 다시 사지 않는 규칙을 rule에서 시험하기로 했다. 10일과 60일은 이웃 숫자를 보는 것이다)
  small:  정한 금액의 절반도 못 산 종목이 자리·날의 10%를 넘게 차지하면 고칠 것으로 본다
  late:   absent가 기준(2%p)에 못 미쳐 규칙으로는 필요 없지만 실제로 생길 일이라 잰다. 거른 손해의 절반 넘게를 세 기간 모두, 두 표 모두에서 되찾으면 주문 프로그램에 넣자고 한다
  rule:   compare.py의 기준을 신호 전부와 30% 놓침 양쪽에서 통과하거나, 세 기간 모두 샤프 지수가 0.05 넘게 나아지면 자세히 본다
결과(2026-12-30, 자료는 2026-12-07까지): 고칠 것이 없다. 규칙은 그대로 둔다. 원래 계좌 코드와 결과가 같은 것을 확인하고 쟀다(차이 0)
  start:  새 계좌는 5거래일 만에 7종목, 10거래일 만에 8~9종목을 채운다. 첫 60거래일에 굴러가던 계좌보다 0.8%p(오차 0.4) 못하고, 그 뒤로는 벌어지지 않는다(245일 뒤에도 0.8%p). 한 번 내는 값이라 고치지 않는다
          새 계좌의 손실 비율은 20일 뒤 40%, 60일 뒤 32%, 120일 뒤 21%, 245일 뒤 8%다(규칙을 고른 자료로 잰 값이라 실제는 이보다 나쁠 수 있다)
  absent: 열흘에 하루 거르면 연 0.6~1.8%p, 닷새에 하루는 0.8~2.4%p, 해마다 2주 쉬면 0~0.8%p, 한 달 쉬면 0.2~0.8%p 손해다. 열흘에 하루가 기준 2%p에 못 미친다
  late:   거른 날의 신호를 하루 늦게 사면 열두 칸 모두 버리는 것보다 같거나 낫지만(0~1.2%p), 절반 넘게 되찾는다는 기준은 채우지 못했다
  again:  판 지 6~20일 만에 다시 산 거래만 20일 초과수익이 0.2%(오차 0.8)로 낮다. 5일 안에 다시 산 것은 2.1%라 '금방 다시 사면 나쁘다'는 모양이 아니다. 거래의 4%다
  small:  정한 금액의 절반도 못 산 종목은 자리·날의 2.4%뿐이다. 계좌 전체로는 정한 금액의 96%를 산다
  rule:   모두 떨어졌다. 변동성에 반비례한 금액은 2022-26이 3.4~4.2%p 나빠지고 최대 하락도 커진다. 많이 흔들리는 종목만 덜 사면 지금과 같다. 덜 살 바에 안 사는 것은 같거나 나쁘다
          60일 안에 다시 사지 않으면 0.0~1.7%p 낫지만 1%p를 넘는 기간이 하나뿐이고, 뜻이 없는 규칙도 이만큼은 움직인다(idea_weak_luck.py)"""
import inspect
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import _root
import compare as K
import final_strategy3 as F
from engine import stats

N, WORK = 60, 5
_X = {}


def patched():
    """final_strategy3.account에 주문을 못 넣은 날(away)과 종목마다의 금액(size), 판 뒤 다시 사지 않는 날 수(rest)를 끼운 것. 모두 비우면 원래와 같다."""
    s = inspect.getsource(F.account)
    for a, b in (("for j in quits:", "for j in ([] if away[t] else quits):"), ("for j, rank, amt, out in buys:", "for j, rank, amt, out in ([] if away[t] else buys):"), ("val / (slots + spare), j)", "val / (slots + spare) * size(t, int(sj[k])), j)"),
                 ("            amt = min(amt, money)\n", "            log.append((t, j, min(amt, money) / amt)); amt = min(amt, money)\n"), ("        trades.append((j, p[\"t\"] - 1, p[\"t\"], t,", "        sold[j] = t; trades.append((j, p[\"t\"] - 1, p[\"t\"], t,"), ("if sj[k] not in pos]", "if sj[k] not in pos and t - sold.get(int(sj[k]), -999) >= rest]")): assert s.count(a) == 1, a; s = s.replace(a, b)
    ns = dict(vars(F)); exec(s, ns); return ns


def init(tags):
    K.init("idea_example", tags); ns = patched(); _X.update(ns=ns, plain=F.account); F.account = lambda D, S, *a, **k: ns["account"](D, held(D, S) if _X.get("late") else S, *a, **k | _X.get("over", {})); clear()


def held(D, S):
    """거른 날의 매수 신호를 다음 날 저녁의 신호에 얹는다. 거르는 날이 이어지면 하루만 살린다."""
    t, j, r = S; w = _X["ns"]["away"][np.minimum(t + 1, D.T - 1)] & (t + 1 < D.T); t, j, r = np.r_[t, t[w] + 1], np.r_[j, j[w]], np.r_[r, r[w]]; i = np.argsort(t, kind="stable"); return t[i], j[i], r[i]



def clear(): D = K._G["D"]; _X["ns"].update(away=np.zeros(D.T, bool), size=lambda t, j: 1., log=[], sold={}, rest=0, LEAST=F.LEAST); _X["over"], _X["late"] = {}, False
def pool(tags): return ProcessPoolExecutor(WORK, initializer=init, initargs=(tags,))
def setup(): D = F.Data(); return D, K.ready(D, {K.BASE: {}})


def same(k):
    """끼운 것이 비어 있으면 원래 계좌와 같은지."""
    clear(); a = K.run(K.BASE, "2022-26", k)[0]; keep, F.account = F.account, _X["plain"]; b = K.run(K.BASE, "2022-26", k)[0]; F.account = keep; return float(np.abs(a - b).max())


# ---------------------------------------------------------------- 새로 시작한 계좌
H = (20, 60, 120, 245)


def fresh(k):
    clear(); D = K._G["D"]; e = K.run(K.BASE, "전체", k)[0]; a = D.day(F.PERIODS["전체"][0]); _X["over"] = dict(warm=0); o = []
    for s in range(a + 120, D.T - max(H) - 2, 60):
        F.PERIODS["시작"] = D.dates[s], D.dates[s + max(H)]; x, r = K.run(K.BASE, "시작", k); y = e.iloc[s - a:s - a + max(H) + 1].to_numpy(); x = x.to_numpy(); o.append(dict(k=k, s=s, **{f"새{h}": (x[h] / x[0] - 1) * 100 for h in H}, **{f"옛{h}": (y[h] / y[0] - 1) * 100 for h in H}, **{f"종목{h}": int(((r.t_in <= s + h) & (r.t_out > s + h)).sum()) for h in (5, 10, 20, 60)}, 점수=float(r[r.t_in <= s + 20]["rank"].mean() * 100)))
    return o


def start():
    D, tags = setup()
    with pool(tags) as ex: print("원래 계좌와의 차이", max(ex.map(same, range(4)))); d = pd.DataFrame([x for o in ex.map(fresh, range(N)) for x in o])
    g = d.groupby("s").mean(); y = D.dates.year.to_numpy()[g.index]; print(f"시작한 날 {len(g)}가지(60거래일 간격) × 계좌 {N}개. 들고 있는 종목 수:", {h: round(d[f"종목{h}"].mean(), 1) for h in (5, 10, 20, 60)}, "| 처음 20일에 산 종목의 점수", round(d.점수.mean(), 1))
    print(pd.DataFrame([{"그 뒤 거래일": h, "새 계좌%": g[f"새{h}"].mean(), "굴러가던 계좌%": g[f"옛{h}"].mean(), "차이%p": (q := g[f"새{h}"] - g[f"옛{h}"]).mean(), "±": q.std() / len(q) ** .5 * max(1, h / 60) ** .5, "새 계좌가 나은 시작일%": (q > 0).mean() * 100, **{f"차이 {n}": q[(y >= a) & (y < b)].mean() for n, (a, b) in {"13-18": (2013, 2019), "19-26": (2019, 2027), "22-26": (2022, 2027)}.items()}, "새 계좌 하위10%": d[f"새{h}"].quantile(.1), "손실 비율%": (d[f"새{h}"] < 0).mean() * 100} for h in H]).round(1).to_string(index=False))


# ---------------------------------------------------------------- 계좌 비교
def away(k, kind):
    D, g = K._G["D"], np.random.default_rng(777 + k); o = np.zeros(D.T, bool)
    if isinstance(kind, float): return g.random(D.T) < kind
    y, m = D.dates.year.to_numpy(), D.dates.month.to_numpy()
    for u in np.unique(y): i = np.flatnonzero(y == u); s = g.integers(0, max(1, len(i) - kind)); o[i[s:s + kind]] = True             # 해마다 아무 때나 한 번 이어서 쉰다
    return o


def size(D, lo, hi):
    if not hasattr(D, "v60"): D.v60 = pd.DataFrame(D.aclose).pct_change(fill_method=None).rolling(60, min_periods=40).std().to_numpy(np.float32); D.vm = np.nanmedian(np.where(D.kosdaq & D.universe(min_value=3e8, min_price=1000), D.v60, np.nan), 1)
    return lambda t, j: float(np.clip(np.nan_to_num(D.vm[t] / D.v60[t, j], nan=1.), lo, hi))


KINDS = {"absent": {"거르지 않음": None, "스무 날에 하루": .05, "열흘에 하루": .1, "닷새에 하루": .2, "해마다 2주 휴가": 10, "해마다 한 달": 21}, "late": {"거르지 않음": None, **{f"{n}, {m}": (x, y) for n, x in (("열흘에 하루", .1), ("닷새에 하루", .2)) for m, y in (("신호를 버림", False), ("하루 살림", True))}}, "rule": {"지금": None, **{f"금액 {n}": dict(size=x) for n, x in {"변동성에 반비례(0.5~1.5배)": (.5, 1.5), "많이 흔들리면 덜(0.5~1배)": (.5, 1.), "덜 흔들리면 더(1~1.5배)": (1., 1.5)}.items()}, "절반도 못 사면 안 산다": dict(LEAST=.5), "다 못 사면 안 산다(95%)": dict(LEAST=.95), **{f"판 뒤 {d}일 안에는 안 산다": dict(rest=d) for d in (20, 10, 60)}}}


def job(a):
    what, name, per, seeds = a; o = []
    for k in seeds:
        clear(); x = KINDS[what][name]
        if what == "late" and x: _X["late"], x = x[1], x[0]
        if x is not None: _X["ns"].update(dict(away=away(k, x)) if what in ("absent", "late") else x | (dict(size=size(K._G["D"], *x["size"])) if "size" in x else {}))
        e, r = K.run(K.BASE, per, k); q = stats(e); o.append(dict(규칙=name, 기간=per, 계좌=k, 연수익=q["CAGR"], 최대하락=q["MDD"], 샤프=q["Sharpe"]))
    return o


def accounts(what, skips=("0", "0.3")):
    D, tags = setup()
    for skip in skips:
        os.environ["COMPARE_SKIP"] = skip
        with pool(tags) as ex: d = pd.DataFrame([x for o in ex.map(job, [(what, n, p, s) for n in KINDS[what] for p in K.PS for s in K.parts(N)]) for x in o])
        t = d.groupby(["규칙", "기간"], sort=False)[["연수익", "최대하락", "샤프"]].mean().unstack("기간").reindex(list(KINDS[what])); print(f"\n[신호를 {'모두 봄' if skip == '0' else '30% 놓침'}, 계좌 {N}개]\n" + t.round({c: 2 if c[0] == "샤프" else 1 for c in t}).to_string())


# ---------------------------------------------------------------- 다시 사기
def one(k): clear(); return K.run(K.BASE, "전체", k)[1].assign(k=k)


def again():
    from weak_points import ahead, table
    os.environ["COMPARE_SKIP"] = "0"; D, tags = setup()
    with pool(tags) as ex: r = pd.concat(ex.map(one, range(N))).sort_values(["k", "j", "t_in"])
    c = pd.DataFrame(D.aclose).ffill().to_numpy(); p = r.groupby(["k", "j"]).t_out.shift(); r["틈"] = r.t_in - p; r["그사이"] = np.where(p.notna(), (c[r.t_in, r.j] / c[p.fillna(0).astype(int), r.j] - 1) * 100, np.nan); r["손익"] = (r.px_out / r.px_in - 1) * 100; q = np.where(r.틈.isna(), 4, np.digitize(r.틈.fillna(0), (6, 21, 61))); L = ["5일 안", "6~20일", "21~60일", "61일 뒤", "처음 산 종목"]
    print(r.assign(q=q).groupby("q").agg(거래=("j", "size"), 종목=("j", "nunique"), 판뒤다시살때까지오른폭=("그사이", "mean"), 거래손익=("손익", "mean"), 이긴비율=("손익", lambda v: (v > 0).mean() * 100), 보유일=("t_out", lambda v: (v - r.t_in[v.index]).mean() if v.index.is_unique else np.nan)).set_axis([L[i] for i in sorted(set(q))]).assign(몫=lambda v: v.거래 / v.거래.sum() * 100).round(1).to_string())
    x = ahead(D, 20); u = pd.DataFrame(dict(t=r.t_in.to_numpy(int) - 1, j=r.j.to_numpy(int), q=q)).value_counts().reset_index(name="w"); table(D, u.t.to_numpy(), u.w.to_numpy(float), x[u.t, u.j], u.q.to_numpy(), L, "산 다음 20거래일 초과수익(%)")


# ---------------------------------------------------------------- 덜 산 종목
def part(k):
    clear(); r = K.run(K.BASE, "전체", k)[1]; g = pd.DataFrame(_X["ns"]["log"], columns=["t_in", "j", "몫"]).drop_duplicates(["t_in", "j"], keep="last"); return r.merge(g, on=["t_in", "j"], how="left").assign(k=k)


def small():
    D, tags = setup()
    with pool(tags) as ex: r = pd.concat(ex.map(part, range(N)))
    L = ["20~50%만 삼", "50~80%", "80~95%", "95% 이상"]; q = pd.cut(r.몫, (0, .5, .8, .95, 9), labels=L); r["자리날"] = r.t_out - r.t_in; r["손익"] = (r.px_out / r.px_in - 1) * 100; g = r.groupby(q, observed=True); print("몫을 못 찾은 거래", int(r.몫.isna().sum()))
    print(pd.DataFrame({"거래%": g.size() / len(r) * 100, "자리·날%": g.자리날.sum() / r.자리날.sum() * 100, "보유일": g.자리날.mean(), "거래손익%": g.손익.mean()}).round(1).to_string()); print("산 금액의 평균(정한 금액 대비 %)", round(r.몫.mean() * 100, 1), "| 자리·날로 잰 평균", round(np.average(r.몫.fillna(1), weights=r.자리날) * 100, 1))


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.unicode.east_asian_width", True); w = sys.argv[1]; os.environ["COMPARE_SKIP"] = "0"
    accounts(w, sys.argv[2:] or ("0", "0.3")) if w in KINDS else globals()[w]()
