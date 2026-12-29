"""설명서에 쓰는 숫자, 표, 그래프 부품. 숫자는 results/results_final3*.csv와 final3_doc_data.py가 저장한 cache/final3_doc_*에서 읽는다."""
import json

import numpy as np
import pandas as pd

from build_cache import CACHE, RESULTS
from engine import TAX

rd = lambda f: json.load(open(CACHE / f"final3_doc_{f}.json", encoding="utf-8")); AC, SG = rd("accounts"), rd("signals"); IX = AC["지수"]
csv = lambda f, k: pd.read_csv(RESULTS / f"results_final3{f}.csv", encoding="utf-8-sig").set_index(k); RS, RU, SH, LU = csv("", ["설정", "기간"]), csv("_rules", ["종류", "규칙", "기간"]), csv("_shake", ["설정", "기간"]), csv("_lucky", ["설정", "기간", "뺀 종목 수"])
P3 = ("2013-18", "2019-26", "2022-26"); PL = ("2013~18", "2019~26", "2022~26"); CFG = {}

n = lambda x, d=1: f"{x:,.{d}f}".replace("-", "−"); s = lambda x, d=1: f"{x:+,.{d}f}".replace("-", "−") if round(x, d) else f"{0:.{d}f}"; p, sp = lambda x, d=1: n(x, d) + "%", lambda x, d=1: s(x, d) + "%"
neg = lambda x, d=1: f'<span class="neg">{sp(x, d)}</span>' if round(x, d) < 0 else sp(x, d)
def dk(t): y, m, d = t.split("-"); return f"{y}년 {int(m)}월 {int(d)}일"
def jo(w, a, b): return w + (a if (ord(w[-1]) - 0xAC00) % 28 else b) if "가" <= w[-1] <= "힣" else w + b                        # 받침에 맞는 조사


def tb(head, rows, cls="", bold=()):
    return f'<div class="scroll"><table class="{cls}"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" + "".join(f'<tr{" class=base" if i in bold else ""}>' + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for i, r in enumerate(rows)) + "</tbody></table></div>"


def rows(items, unit="%", d=1, lab="8.5em", lo=None, hi=None, sign=False):
    """가로 막대. items: (이름, 값[, 표시할 글자]). 0을 기준으로 좌우로 뻗는다."""
    v = [x[1] for x in items]; lo, hi = min(0, *v) if lo is None else lo, max(0, *v) if hi is None else hi; q = lambda x: (x - lo) / (hi - lo) * 100
    return f'<div class="rows" style="--lab:{lab}">' + "".join(f'<div class="row"><span>{i[0]}</span><span class="trk"><i class="{"neg" if i[1] < 0 else ""}" style="left:{q(min(0, i[1])):.2f}%;width:{q(max(0, i[1])) - q(min(0, i[1])):.2f}%"></i></span><b>{i[2] if len(i) > 2 else (s if sign else n)(i[1], d) + unit}</b></div>' for i in items) + "</div>"


def fig(i, h, aria, cap, cfg, leg=None):
    CFG[i] = cfg; L = leg if leg is not None else "".join(f'<span style="--c:var(--{cfg["c"][k]})">{k}</span>' for k in cfg["s"]); return f'<figure><div class="leg">{L}</div><div class="box"><svg id="{i}" data-h="{h}" role="img" aria-label="{aria}"></svg></div><figcaption>{cap}</figcaption></figure>'


def example(i):
    e = AC["예시"][i]; c, a, b = e["c"], *(min(min(e[k]) for k in "cmu"), max(max(e[k]) for k in "cmu")); st = next(q for q in (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000) if (b - a) / q <= 5); R = b - a; side = lambda k: -34 if sum(.06 * R < c[i] - c[k] < .24 * R for i in range(max(k - 7, 0), min(k + 8, len(c)))) <= sum(.06 * R < c[k] - c[i] < .24 * R for i in range(max(k - 7, 0), min(k + 8, len(c)))) else 34; mo = [[k, f"{int(t[5:7])}월"] for k, t in enumerate(e["t"]) if k and t[5:7] != e["t"][k - 1][5:7]][::2]; z = e["매도"] - 1
    one = fig(f"ex{i}", 310, f"{e['이름']}의 종가, 250일 이동평균, 상단선과 매매 시점", f"{e['이름']}({e['코드']})의 가격. {dk(e['t'][e['신호']])}에 신호가 나왔고 점수는 {n(e['점수'], 0)}점이었다. 다음 거래일 종가 {e['매수가']:,.0f}원에 샀다.",
              dict(t=e["t"], s={"종가": c, "상단선": e["u"], "250일 평균": e["m"]}, c={"종가": "ink", "상단선": "d", "250일 평균": "w"}, y=[a - (b - a) * .12, b + (b - a) * .14], k=list(range(int(np.ceil(a / st) * st), int(b) + 1, st)), kf="int", f="px", x=mo, m=[[e["매수"], c[e["매수"]], "매수", side(e["매수"]), "end"], [e["매도"], c[e["매도"]], "매도", side(e["매도"]), "middle"]]))
    two = fig(f"es{i}", 200, f"{e['이름']}의 모델 점수", f"같은 종목의 점수(5일 평균). " + (f"신호일의 {n(e['점수'], 0)}점은 그날 하루의 점수라 그림의 {n(e['s'][e['신호']], 0)}점보다 높다. " if e["점수"] - e["s"][e["신호"]] > 5 else "") + f"{dk(e['t'][z])} 저녁에 {n(e['팔때'], 0)}점이었고" + (f"(보유 기간의 {n(e['없음'], 0)}%는 거래대금이 줄어 모델이 점수를 매기지 않았고, 그날은 50점으로 친다)" if e["없음"] > 1 else "") + f", 그날 {n(e['새점수'], 0)}점짜리 {e['새종목']}의 신호가 나왔다. {n(e['새점수'] - e['팔때'], 0)}점 차이라 다음 거래일 종가 {e['매도가']:,.0f}원에 팔고 {jo(e['새종목'], '을', '를')} 샀다. 산 지 {e['보유일']}거래일 만이고, 비용을 뺀 수익률은 {sp(e['수익'])}다.",
              dict(t=e["t"], s={"점수": e["s"]}, c={"점수": "w"}, y=[0, 104], k=[0, 50, 100], kf="pt", f="pt", x=mo, m=[[e["신호"], e["s"][e["신호"]], "신호", 34, "end"], [z, e["s"][z], "교체 결정", -30 if e["s"][z] < 70 else 34, "middle"]]), "")
    return one + two


cnt = lambda o: f"{o['2013-18'][0] + o['2019-26'][0]:,}"; ex3 = lambda o: [neg(o[q][1]) for q in P3]
CON = tb(["40일 초과수익", *PL, "신호 수"], [[k, *ex3(v), cnt(v)] for k, v in SG["조건별"].items()], "num", {1})
