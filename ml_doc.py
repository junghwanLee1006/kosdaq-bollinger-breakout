"""기술설명서 ml_tech_doc.html을 만든다. 숫자는 결과 파일(results_ml_*.csv)과 ml_doc_data.py가 저장한 cache/ml_doc_*에서 읽는다.
설정을 바꿔 다시 만들 때는 숫자를 해석한 문장도 함께 읽고 고쳐야 한다. 본문의 ⟦ ⟧ 안은 파이썬 식이다."""
import html
import json
import re

import numpy as np
import pandas as pd

from build_cache import CACHE
from engine import TAX
from ml_account import CAP
from short_ml import MIN_PRICE, MIN_VALUE, SEEDS

rd = lambda f: json.load(open(CACHE / f, encoding="utf-8")); csv = lambda f, k: pd.read_csv(f, encoding="utf-8-sig").set_index(k)
ACC, SC, IMP = rd("ml_doc_account.json"), rd("ml_doc_score.json"), rd("ml_doc_importance.json"); cur = pd.read_parquet(CACHE / "ml_doc_curve.parquet")
A20, A10, KP, KQ = ACC["매주 20종목, 하위 50%"], ACC["매주 10종목, 하위 50%"], ACC["KOSPI"], ACC["KOSDAQ"]; P20 = SC["예측력"]["20"]
MON, LIM, MOD, BIAS = csv("results_ml_final_money.csv", ["이름", "방식"]), csv("results_ml_final_limit.csv", ["이름", "방식"]), csv("results_ml_final_model.csv", ["이름", "방식"]), csv("results_ml_audit_bias.csv", "시험")
W10, N20, N10 = "매주 10종목, 하위 50%", "매주 20종목, 하위 50%", "매주 10종목, 하위 50%"

n = lambda x, d=1: f"{x:,.{d}f}".replace("-", "−")
s = lambda x, d=1: f"{x:+,.{d}f}".replace("-", "−")
p, sp = lambda x, d=1: n(x, d) + "%", lambda x, d=1: s(x, d) + "%"
won = lambda m: f"{m * 1000:,.0f}만원"                                                       # 시작 1,000만원 기준 배수 -> 금액


def boot(t): return [float(x) for x in re.match(r"(-?[\d.]+)%p/년, 90% 구간 (-?[\d.]+)~(-?[\d.]+), 0 이하 확률 ([\d.]+)", t).groups()]


def tb(head, rows, cls="", cap=""):
    c = f"<caption>{cap}</caption>" if cap else ""
    return f'<div class="scroll"><table class="{cls}">{c}<thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows) + "</tbody></table></div>"


def rows(items, unit="%", d=1, lab="8.5em", lo=None, hi=None, sign=False):
    """가로 막대. items: (이름, 값[, 표시할 글자]). 0을 기준으로 좌우로 뻗는다."""
    v = [x[1] for x in items]; lo, hi = min(0, *v) if lo is None else lo, max(0, *v) if hi is None else hi; q = lambda x: (x - lo) / (hi - lo) * 100
    return f'<div class="rows" style="--lab:{lab}">' + "".join(f'<div class="row"><span>{i[0]}</span><span class="trk"><i class="{"neg" if i[1] < 0 else ""}" style="left:{q(min(0, i[1])):.2f}%;width:{q(max(0, i[1])) - q(min(0, i[1])):.2f}%"></i></span><b>{i[2] if len(i) > 2 else (s if sign else n)(i[1], d) + unit}</b></div>' for i in items) + "</div>"


# 1. 요약 -------------------------------------------------------------------------------------------------------------
SET = tb(["항목", "값", "상태"], [
    ["대상 종목", f"종가 {MIN_PRICE:,}원 이상, 20일 평균 거래대금 {MIN_VALUE / 1e8:g}억원 이상인 코스피·코스닥 보통주", "확정"], ["점수", f"학습 표본을 달리한 모델 {len(SEEDS)}개의 평균. 예측 기간은 5·10·20거래일", "확정"], ["매수 한도", f"종목마다 20일 평균 거래대금의 {CAP * 100:g}%", "확정"],
    ["확인 주기", "매주 한 번, 정한 요일의 장 마감 후", "권장"], ["매도 기준", "순위가 하위 50%로 내려가거나 대상 종목에서 빠질 때", "권장"], ["종목 수", "시작 자금 500만원 이하는 10종목, 1,000만원은 20종목", "권장"]])

# 4. 대상 종목 ----------------------------------------------------------------------------------------------------------
WHY = ["", "종목코드 끝자리가 0인 종목", "합병을 위해 만든 서류상 회사", "1년치 지표를 계산할 수 있어야 한다", "정지된 날이 끼면 지표가 왜곡된다", "가격이 매우 낮은 종목(동전주)을 뺀다", "거래가 너무 적으면 사고팔기 어렵다"]; c0 = SC["조건"][0][1]
FUN = '<div class="fun">' + "".join(f'<div><span>{a}<small>{w}</small></span><span class="trk"><i style="left:0;width:{b / c0 * 100:.1f}%"></i></span><b>{b:,}</b></div>' for (a, b), w in zip(SC["조건"], WHY)) + "</div>"

# 5. 지표 --------------------------------------------------------------------------------------------------------------
FEAT = [("기간별 수익률", [("r1 r2 r3 r5 r10", "최근 1·2·3·5·10거래일 수익률"), ("r20 r60 r120 r249", "최근 20·60·120·249거래일 수익률")]),
        ("밤사이·장중 움직임", [("on1 on5 on20", "전일 종가에서 당일 시가까지의 수익률. 당일 값, 5일 합, 20일 합"), ("day1 day5 day20", "당일 시가에서 종가까지의 수익률. 당일 값, 5일 합, 20일 합")]),
        ("가격 위치", [("pos1 pos5", "그날 저가와 고가 사이에서 종가의 위치. 당일 값, 5일 평균"), ("hi20 hi250", "최근 20일 최고가, 250일 최고 종가보다 얼마나 낮은가"), ("z20 z250", "(종가 − 이동평균) ÷ 표준편차. 20일, 250일"), ("rz1 rz5", "1일, 5일 수익률 ÷ 60일 변동성")]),
        ("변동성", [("sd20 sd60", "일 수익률의 표준편차. 20일, 60일"), ("sdr", "sd20 ÷ sd60. 최근 변동성이 커졌는가"), ("max20 min20", "최근 20일 중 가장 큰, 가장 작은 일 수익률"), ("hl20", "하루 변동폭(고가 ÷ 저가 − 1)의 20일 평균")]),
        ("거래량·유동성", [("vr1 vr5", "당일 거래대금 ÷ 20일 평균, 5일 평균 ÷ 60일 평균"), ("turn", "회전율. 20일 평균 거래대금 ÷ 시가총액"), ("val", "20일 평균 거래대금"), ("illiq", "일 수익률 절댓값 ÷ 거래대금의 20일 평균. 적은 돈에 가격이 크게 움직일수록 크다"), ("upv", "20일 거래대금 중 오른 날의 비중")]),
        ("규모·가격대·시장", [("mcap", "시가총액"), ("price", "종가"), ("kosdaq", "코스닥이면 1, 코스피면 0. 표의 값은 코스닥 종목의 비율")])]
assert sum(len(a.split()) for _, g in FEAT for a, _ in g) == len(SC["성향"]) == 38
pc = lambda a, i: " / ".join(f"{SC['성향'][x][i]:.0f}" + ("%" if x == "kosdaq" else "") for x in a.split())
FTAB = '<div class="scroll"><table class="feat"><thead><tr><th>지표</th><th>계산</th><th>점수 상위 10%</th><th>점수 하위 10%</th></tr></thead>' + "".join(f'<tbody><tr class="grp"><th colspan="4">{g} ({sum(len(a.split()) for a, _ in f)}개)</th></tr>' + "".join(f"<tr><td><code>{a.replace(' ', '</code> <code>')}</code></td><td>{t}</td><td>{pc(a, 0)}</td><td>{pc(a, 1)}</td></tr>" for a, t in f) + "</tbody>" for g, f in FEAT) + "</table></div>"
IBAR = rows([(g, max(IMP[g], 0), n(IMP[g], 0) + "%") for g, _ in sorted(FEAT, key=lambda x: -IMP[x[0]])], lab="9.5em")

# 6. 학습 --------------------------------------------------------------------------------------------------------------
Y0, Y1 = 2011, 2027; q = lambda y: (y - Y0) / (Y1 - Y0) * 100
WALK = '<div class="rows walk" style="--lab:3em">' + "".join(f'<div class="row"><span>{y}</span><span class="trk"><i class="tr" style="left:0;width:{q(y):.2f}%"></i><i style="left:{q(y):.2f}%;width:{q(Y0 + 1):.2f}%"></i></span></div>' for y in range(2013, 2027)) + '<div class="row ax"><span></span><span class="trk">' + "".join(f'<em style="left:{q(y):.2f}%">{y}</em>' for y in range(2011, 2028, 4)) + "</span></div></div>"
one = [MOD.loc[(f"모델 {k}번만, 한도 없음", W10), "후"] for k in SEEDS]; avg6 = MOD.loc[("6개 평균, 한도 없음", W10), "후"]

# 7. 예측력 ------------------------------------------------------------------------------------------------------------
DEC = rows([(f"{'상위' if i == 9 else '하위' if i == 0 else ''} {(9 - i) * 10}~{(10 - i) * 10}%".strip() if i not in (0, 9) else ("상위 10%" if i == 9 else "하위 10%"), SC["십분위"]["20"][i]) for i in range(9, -1, -1)], d=2, lab="5.2em", sign=True)
mean = lambda ys, k: np.mean([P20["연도"][str(y)][k] for y in ys])
ptab = lambda lab, v: [lab, n(v[0], 3), sp(v[1], 2), sp(v[3], 2)]
PRED = tb(["연도", "순위 상관", "상위 10%의 20일 초과수익", "상위 1%의 20일 초과수익"], [ptab(y if y != "2026" else "2026(12월 7일까지)", v) for y, v in P20["연도"].items()] + [[f"<b>{x}</b>" for x in ptab(a, [P20["변화"][k][i] for k in ("ic", "상위10", "상위10", "상위1")])] for i, a in enumerate(("2013~2021 월평균", "2022 이후 월평균"))], "num")

# 9. 비용 --------------------------------------------------------------------------------------------------------------
TX = tb(["적용 시작일", "매도할 때 내는 세금"], [[a if a != "2010-01-01" else "2019-06-02까지", p(b * 100, 2)] for a, b in TAX], "num narrow")

# 10. 성과 -------------------------------------------------------------------------------------------------------------
PERF = tb(["", "매주 20종목", "매주 10종목", "코스피", "코스닥"], [
    ["최종 잔고", *[f"<b>{won(x)}</b>" for x in (cur[N20].iloc[-1], cur[N10].iloc[-1], KP["최종"], KQ["최종"])]], ["계좌 30개의 범위", *[f"{x['최저'] * 1000:,.0f}만~{x['최고'] * 1000:,.0f}만원" for x in (A20, A10)], "", ""], ["연 수익률, 전체 기간", *[p(x["전체"]) for x in (A20, A10, KP, KQ)]], ["연 수익률, 2013~2018", *[p(x["전"]) for x in (A20, A10, KP, KQ)]],
    ["연 수익률, 2019 이후", *[p(x["후"]) for x in (A20, A10, KP, KQ)]], ["누적 수익률, 2022 이후", *[sp(x["누적2022후"]) for x in (A20, A10, KP, KQ)]], ["최대 하락", *[p(x["MDD"]) for x in (A20, A10, KP, KQ)]], ["계좌에서 주식이 차지한 비중", *[p(x["주식비중"], 0) for x in (A20, A10)], "", ""], ["주식에 들어간 돈만의 연 수익률", *[p(x["투입금수익"]) for x in (A20, A10)], "", ""], ["일주일 주문 수", *[f"{x['주당주문']:.1f}건" for x in (A20, A10)], "", ""]], "num")
yr = cur[[N20, N10, "KOSPI", "KOSDAQ"]].resample("YE").last(); yr = (yr / yr.shift(1).fillna(1.) - 1) * 100
YEAR = tb(["연도", "매주 20종목", "매주 10종목", "대상 종목 평균", "코스피", "코스닥"], [[t.year if t.year < 2026 else "2026(12월 7일까지)", *[f'<span class="{"neg" if x < 0 else ""}">{sp(x)}</span>' for x in (*r[:2], SC["대상평균연도"][str(t.year)], *r[2:])]] for t, r in zip(yr.index, yr.to_numpy())], "num")
caps, ns = (300, 500, 1000, 2000, 3000, 5000), (10, 20, 30, 40); g = lambda c, k, col="후": MON.loc[(f"2019년 시작, {c:,}만", f"매주 {k}종목, 하위 50%"), col]
MONEY = tb(["시작 자금", *[f"{k}종목" for k in ns]], [[f"{c:,}만원", *[(f"<b>{p(g(c, k))}</b>" if g(c, k) > KP["후"] else p(g(c, k))) for k in ns]] for c in caps] + [["일주일 주문 수", *[f"{g(1000, k, '주당주문'):.0f}건" for k in ns]]], "num")
lim = lambda c, m, col="후": LIM.loc[(f"한도 {c}, {m:,}만", W10), col]
LTAB = tb(["매수 한도", "500만원", "1,000만원", "3,000만원", "하루 거래대금의 5%를 넘긴 매수(1,000만원)"], [[c, *[p(lim(c, m)) for m in (500, 1000, 3000)], p(lim(c, 1000, "매수5초과"))] for c in ("0.1%", "0.3%", "0.5%", "1%", "없음")], "num")
B = {(i, y): boot(A20[f"{i} 대비 {y}"]) for i in ("KOSPI", "KOSDAQ") for y in ("2013", "2019", "2022")}
BTAB = tb(["비교 기간", "코스피 대비 초과수익(연)", "90% 구간", "0 이하일 확률", "코스닥 대비 초과수익(연)", "90% 구간", "0 이하일 확률"], [[f"{y}년 이후", *[x for i in ("KOSPI", "KOSDAQ") for x in (s(B[i, y][0]) + "%p", f"{s(B[i, y][1])} ~ {s(B[i, y][2])}%p", f"{B[i, y][3] * 100:.0f}%")]] for y in ("2013", "2019", "2022")], "num")

# 11. 검증 -------------------------------------------------------------------------------------------------------------
b = lambda k: p(BIAS.loc[k, "전체"])
CHECK = tb(["확인한 것", "방법", "결과"], [
    ["미래 정보가 섞이지 않는가", "자료가 2014-03-14에 끝난 것처럼 자르고 지표부터 점수까지 처음부터 다시 계산했다", "전체 자료로 만든 지표, 점수와 100% 같다"], ["계좌 계산이 맞는가", "원화 단위로 움직이는 모의계좌를 따로 만들어 계좌 15개의 매일 잔고를 비교했다", "차이가 1조분의 1보다 작다"], ["규칙 자체가 수익을 부풀리지 않는가", "점수 대신 무작위 숫자를 넣고 같은 규칙으로 운용했다", f"연 {b('가짜 점수')}에 그친다. 실제 점수는 연 {b('기준')}"],
    ["체결가 가정이 현실적인가", "가정한 가격을 그날의 실제 거래 평균가(거래대금 ÷ 거래량)로 바꿨다", f"연 {b('기준')}에서 {b('체결=실제 평균가')}로 거의 같다"], ["주문이 늦으면 어떻게 되는가", "신호보다 하루, 사흘 늦게 매매했다", f"연 {b('신호 지연 1일')}, {b('신호 지연 3일')}로 낮아진다"], ["사라진 종목도 들어 있는가", "2013년 이후 대상이 된 적 있는 종목을 확인했다", f"{SC['상폐포함'][0]:,}종목 가운데 {SC['상폐포함'][1]}종목은 지금 상장폐지 상태이며 모두 포함했다"]])
worst = {}
for r, nm, i, o in A20["최악"]: worst.setdefault(nm, (r, i, o))
wv = lambda nm: f"{nm} {p(worst[nm][0], 0)}"

SECT = ["요약", "처리 흐름", "데이터", "대상 종목", "입력 지표", "모델과 학습", "점수와 예측력", "매매 규칙", "백테스트 방법", "성과", "검증", "한계와 위험", "설치와 실행", "파일 구성", "용어"]
h2 = lambda t: f'<h2 id="s{SECT.index(t) + 1}">{SECT.index(t) + 1}. {t}</h2>'
NAV = "".join(f'<a href="#s{i + 1}">{i + 1}. {t}</a>' for i, t in enumerate(SECT))

BODY = """
<header><h1>머신러닝 종목 순위 전략 기술설명서</h1>
<p class="lead">코스피와 코스닥의 보통주를 매주 한 번 점수로 줄 세워 사고파는 전략이다. 이 문서는 전략이 무엇을 보고 어떻게 고르는지, 과거 자료에서 얼마나 벌었는지, 그 결과를 어디까지 믿을 수 있는지 설명한다.</p>
<p class="meta">작성일 2026-12-22 · 가격 자료 2010-01-04 ~ 2026-12-07 · 단계: 백테스트(실제 매매 기록 없음)</p></header>

<section>⟦h2("요약")⟧
<p>이 전략은 과거 가격과 거래량만 써서, 앞으로 5·10·20거래일 동안 다른 종목보다 많이 오를 종목을 예측한다. 매주 한 번 점수를 확인해 상위 10% 안의 종목을 사고, 순위가 절반 아래로 내려가면 판다. 한 종목은 하루 평균 거래대금의 ⟦f"{CAP * 100:g}"⟧%까지만 산다.</p>
<p>아래는 2013년 1월에 1,000만원으로 시작해 매주 20종목 방식으로 운용한 백테스트 결과다. 비용과 세금을 뺐고, 조건을 조금씩 달리한 계좌 30개의 평균이다.</p>
<dl class="key"><div><dt>최종 잔고</dt><dd>⟦won(cur[N20].iloc[-1])⟧</dd><dd>코스피 ⟦won(KP["최종"])⟧</dd></div><div><dt>연 수익률</dt><dd>⟦p(A20["전체"])⟧</dd><dd>코스피 ⟦p(KP["전체"])⟧</dd></div><div><dt>2022년 이후 누적</dt><dd>⟦sp(A20["누적2022후"], 0)⟧</dd><dd>코스피 ⟦sp(KP["누적2022후"], 0)⟧</dd></div><div><dt>최대 하락</dt><dd>⟦p(A20["MDD"], 0)⟧</dd><dd>코스피 ⟦p(KP["MDD"], 0)⟧</dd></div></dl>
<figure><div class="leg"><span style="--c:var(--d)">매주 20종목</span><span class="band" style="--c:var(--d)">매주 20종목 계좌 30개의 범위</span><span style="--c:var(--w)">매주 10종목</span><span style="--c:var(--k)">코스피</span><span style="--c:var(--q)">코스닥</span></div><div class="box"><svg id="acc" data-h="390" role="img" aria-label="1,000만원으로 시작한 계좌 잔고 추이. 연도별 값은 10장 표에 있다."></svg></div><figcaption>1,000만원으로 시작한 잔고. 세로축은 같은 간격이 같은 배수를 뜻한다(로그 눈금).</figcaption></figure>
<h3>결과를 읽는 법</h3>
<ul>
<li><b>점수에는 예측력이 있다.</b> 점수와 이후 20거래일 수익률의 순위 상관은 해마다 ⟦n(min(v[0] for v in P20["연도"].values()), 2)⟧~⟦n(max(v[0] for v in P20["연도"].values()), 2)⟧이고, 월평균이 양수인 달이 ⟦p(P20["양수월"], 0)⟧다.</li>
<li><b>코스피보다 낫다는 근거는 부족하다.</b> 2013년 이후 코스피를 연 ⟦n(B["KOSPI", "2013"][0])⟧%p 앞섰지만, 이 차이가 실제로는 0 이하일 확률이 ⟦f'{B["KOSPI", "2013"][3] * 100:.0f}'⟧%다. 2022년 이후에는 연 ⟦n(-B["KOSPI", "2022"][0])⟧%p 뒤졌다.</li>
<li><b>상위 종목의 이점이 줄고 있다.</b> 점수 상위 1% 종목이 20거래일 동안 대상 종목 평균보다 더 오른 폭은 2013~2021년 ⟦p(P20["변화"]["상위1"][0])⟧p에서 2022년 이후 ⟦p(P20["변화"]["상위1"][1])⟧p로 줄었다. 한 번 사고파는 비용 ⟦p(A20["왕복비용2022후"])⟧를 겨우 넘는 수준이다.</li>
<li><b>계좌가 커질수록 수익률이 낮아진다.</b> 매수 한도 때문에 남는 돈이 현금으로 묶인다. 2022년 이후 계좌에서 주식이 차지한 비중은 평균 ⟦p(A20["주식비중2022후"], 0)⟧였다.</li>
</ul>
<h3>설정값</h3>
<p>‘확정’은 정해진 값이고, ‘권장’은 백테스트를 근거로 제안하는 값이라 바꿀 수 있다.</p>
⟦SET⟧
<p class="note">같은 폴더에 있는 코스닥 돌파 전략(<code>final_strategy3.py</code>)은 별개의 전략이다. 그 전략은 이 모델의 순위를 살 종목의 순서와 바꿀 종목을 정하는 데 쓴다. 자세한 내용은 <a href="final3_doc.html" style="color:var(--acc)">코스닥 250일 돌파 전략 설명서(3차)</a>에서 다룬다.</p>
</section>

<section>⟦h2("처리 흐름")⟧
<p>시세 읽기부터 성과 점검까지 여섯 단계로 나뉜다. 새 시세가 들어오면 1단계부터 다시 실행한다.</p>
<ol class="steps">
<li><b>시세 읽기</b><p>KRX 일별 시세 데이터베이스를 읽기 전용으로 열어 연도별 파일로 옮긴다.</p><small><code>build_cache.py</code> → <code>cache/prices_연도.parquet</code></small></li>
<li><b>수정주가와 행렬</b><p>액면분할, 증자, 감자를 반영한 가격을 만들고 날짜 × 종목 표로 정리한다.</p><small><code>prep.py</code> → <code>cache/m_*.npy</code> (4,167거래일 × 3,711종목)</small></li>
<li><b>지표 계산</b><p>조건에 맞는 종목을 고르고, 지표 38개를 같은 날 종목끼리의 순위로 바꾼다.</p><small><code>short_ml.py build</code> → <code>cache/ml_X.npy</code> (약 519만 행)</small></li>
<li><b>학습과 예측</b><p>해마다 그 전까지의 자료로 모델 18개를 새로 학습하고, 그해 종목에 점수를 매긴다.</p><small><code>short_ml.py 5 10 20</code> → <code>cache/ml_score_5.npy</code>, <code>ml_score_10.npy</code>, <code>ml_score_20.npy</code></small></li>
<li><b>순위와 매매</b><p>세 예측 기간의 점수를 합쳐 순위를 정하고, 매매 규칙에 따라 계좌를 운용한다.</p><small><code>ml_account.py</code></small></li>
<li><b>성과와 점검</b><p>자금, 종목 수, 한도를 바꿔 성과를 계산하고 계산이 맞는지 확인한다.</p><small><code>ml_final.py</code>, <code>ml_curve.py</code>, <code>ml_audit.py</code> → <code>results_ml_*.csv</code></small></li>
</ol></section>

<section>⟦h2("데이터")⟧
⟦tb(["자료", "쓰는 항목", "규모"], [["종목 일별 시세<br><code>krx.sqlite3</code>의 <code>daily_prices</code>", "시가, 고가, 저가, 종가, 전일 대비, 거래량, 거래대금, 시가총액, 상장주식수", "<span class=nw>2010-01-04 ~ 2026-12-07</span><br>4,167거래일 × 3,711종목<br>약 940만 행<br>상장폐지 종목 포함"], ["지수<br><code>market_data.sqlite3</code>의 <code>market_prices</code>", "코스피, 코스닥 종가", "같은 기간"]])⟧
<h3>수정주가</h3>
<p>거래소는 액면분할, 병합, 무상증자처럼 가격이 끊기는 날에 기준가를 새로 정한다. 기준가(종가 − 전일 대비)를 전일 종가로 나눈 값이 그날의 조정 계수다. 과거 가격에 그 뒤의 계수를 모두 곱하면 끊김 없는 수정주가가 된다. 원자료를 그대로 쓰면 틀리는 세 경우는 따로 처리한다.</p>
<ul><li>거래정지가 풀리는 날 기준가만 새로 정해지고 주식 수가 그대로면, 가격 변화를 실제 손익으로 본다.</li><li>감자나 병합이 기준가에 반영되지 않았으면 주식 수가 줄어든 비율로 조정한다.</li><li>무상증자로 늘어난 주식은 신주가 상장될 때까지 팔 수 없는 것으로 본다.</li></ul>
<p>현금 배당은 수익에 더하지 않았다. 비교하는 지수도 배당을 뺀 값이다.</p>
<h3>없는 자료</h3>
<p>장중(분 단위) 가격, 업종, 관리종목·투자경고 지정 여부, 재무제표는 쓰지 않는다. 그래서 관리종목이나 투자경고 종목도 걸러지지 않은 채 점수를 받는다.</p>
</section>

<section>⟦h2("대상 종목")⟧
<p>날마다 아래 조건을 모두 통과한 종목만 점수를 받는다. 마지막 자료일인 2026-12-07에는 상장 종목 ⟦f"{c0:,}"⟧개 가운데 ⟦f'{SC["마지막날"][1]:,}'⟧개(코스피 ⟦SC["마지막날"][2]⟧, 코스닥 ⟦SC["마지막날"][3]⟧)가 남았다.</p>
<figure>⟦FUN⟧<figcaption>2026-12-07 기준. 위에서부터 조건을 하나씩 더했을 때 남는 종목 수.</figcaption></figure>
<p>하루 평균 대상 종목은 2013년 ⟦SC["연평균"]["2013"][0]⟧개에서 2021년 ⟦f'{SC["연평균"]["2021"][0]:,}'⟧개까지 늘었고, 2026년에는 ⟦f'{SC["연평균"]["2026"][0]:,}'⟧개다. 가격과 거래대금 조건은 매일 다시 확인하므로, 보유 중인 종목도 조건에서 벗어나면 팔 대상이 된다.</p>
</section>

<section>⟦h2("입력 지표")⟧
<p>지표 38개는 모두 그날 종가까지의 자료로 계산한다. 그런 다음 코스닥 여부를 뺀 37개를 같은 날 대상 종목끼리의 순위(0~1)로 바꾼다. 순위로 바꾸면 시장 전체가 오르내린 영향이 사라지고, 극단적인 값 하나에 모델이 끌려가지 않는다.</p>
<p>표의 오른쪽 두 열은 점수가 높은 종목과 낮은 종목이 어떤 종목인지 보여준다. 대상 종목 전체를 0~100으로 줄 세웠을 때의 중앙값이며, 50이면 보통이다.</p>
⟦FTAB⟧
<p>점수가 높은 종목은 <b>최근에 덜 올랐고, 변동성이 작고, 거래대금이 적은 작은 종목</b>이다. 점수가 낮은 종목은 한 달 사이 크게 올랐고, 변동성과 회전율이 매우 높다. 모델은 이런 과열 종목을 피하는 데 강하다.</p>
<h3>무엇이 점수를 좌우하나</h3>
<figure>⟦IBAR⟧<figcaption>지표 묶음의 값을 무작위로 섞었을 때 순위 상관이 줄어드는 비율. 클수록 모델이 많이 기대는 정보이고, 0 근처면 없어도 예측력이 그대로다. 5일, 20일 모델을 2014·2017·2020·2023·2026년에 시험한 평균.</figcaption></figure>
</section>

<section>⟦h2("모델과 학습")⟧
<p>모델이 맞히려는 값은 수익률 자체가 아니라 <b>같은 날 종목끼리의 수익률 순위</b>다. 신호 다음 거래일 시가에 사서 h거래일 뒤 시가에 팔 때의 수익률을 계산하고, 그날 대상 종목 안에서 순위를 매긴다.</p>
⟦tb(["항목", "값"], [["알고리즘", "그래디언트 부스팅 결정트리(scikit-learn <code>HistGradientBoostingRegressor</code>)"], ["예측 기간 h", "5, 10, 20거래일"], ["나무 수, 학습률", "150개, 0.05"], ["나무당 최대 잎, 잎당 최소 표본", "31개, 1,000개"], ["L2 규제(<code>l2_regularization</code>)", "10"], ["모델당 학습 표본", "그때까지의 전체 표본에서 무작위로 뽑은 30만 행"], ["모델 수", f"해마다 표본 {len(SEEDS)}가지 × 예측 기간 3가지 = 18개"]])⟧
<h3>해마다 다시 학습한다</h3>
<figure><div class="leg"><span style="--c:var(--tr)">학습에 쓰는 기간</span><span style="--c:var(--w)">점수를 매기는 기간</span></div>⟦WALK⟧<figcaption>각 줄이 그해의 모델이다. 첫 거래일 전까지의 자료로 학습하고 그해 1년을 예측한다. 자료는 2010년부터 있지만 250일 지표를 계산해야 해서 학습은 2011년부터 시작한다.</figcaption></figure>
<h3>미래 정보를 막는 장치</h3>
<ul><li>학습 마감일까지 매도가 끝난 표본만 학습에 쓴다. 거래정지로 매도가 늦어진 표본도 뺀다.</li><li>수정주가 계수는 나중에 일어날 분할과 감자로 정해진다. 곱셈 끝자리의 작은 차이가 동점 종목의 순서를 가르지 않도록 지표를 소수 10자리에서 반올림한다.</li></ul>
<h3>모델 여섯 개를 평균하는 이유</h3>
<p>학습 표본만 바꿔도 결과가 크게 달라진다. 2019년에 시작해 한도 없이 매주 10종목을 운용하면, 모델 하나만 쓸 때의 수익률은 연 ⟦p(min(one))⟧에서 ⟦p(max(one))⟧까지 벌어진다. 여섯 개를 평균하면 연 ⟦p(avg6)⟧로 하나씩 쓸 때의 평균(⟦p(np.mean(one))⟧)과 비슷하다. 평균은 수익률을 높이는 장치가 아니라, 어떤 표본이 뽑혔는지에 따른 운을 줄이는 장치다.</p>
</section>

<section>⟦h2("점수와 예측력")⟧
<p>모델 18개의 예측값을 세 단계로 합쳐 종목마다 점수 하나를 만든다.</p>
<ol><li>같은 기간을 예측한 모델 ⟦len(SEEDS)⟧개의 예측값을 평균한다.</li><li>5일, 10일, 20일 예측을 각각 같은 날 종목끼리의 순위로 바꾼다.</li><li>세 순위를 더해 다시 순위를 매긴다. 이 값이 점수이며 1에 가까울수록 좋다.</li></ol>
<figure>⟦DEC⟧<figcaption>점수 구간별로 이후 20거래일 수익률이 그날 대상 종목 평균보다 얼마나 높았는지(초과수익). 2013~2026년 날짜별 평균이며 비용을 빼기 전이다.</figcaption></figure>
<p>점수가 높을수록 이후 수익률이 높다. 다만 나쁜 종목을 가려내는 힘이 더 세다. 하위 10%는 평균보다 ⟦n(-SC["십분위"]["20"][0])⟧% 덜 오르고 상위 10%는 ⟦n(SC["십분위"]["20"][9])⟧% 더 오른다. 이 전략은 공매도를 하지 않으므로 위쪽의 작은 이점만 쓸 수 있다.</p>
<h3>연도별 예측력</h3>
⟦PRED⟧
<p>순위를 맞히는 힘은 줄지 않았지만 <b>상위 종목의 초과수익은 줄었다</b>. 상위 1%의 감소는 우연으로 보기 어렵다(월평균 차이의 t값&nbsp;⟦n(P20["변화"]["상위1"][2])⟧). 매수 종목은 거의 모두 상위 1% 안에서 나오고(중앙값은 상위 ⟦n(A20["매수순위중앙"])⟧%) 평균 ⟦f'{A20["보유평균"]:.0f}'⟧거래일을 보유하므로, 이 변화는 성과에 바로 이어진다.</p>
<p>주식에 들어간 돈의 연 수익률은 2013~2021년 ⟦p(A20["투입금2021전"], 0)⟧에서 2022년 이후 ⟦p(A20["투입금2022후"], 0)⟧로 떨어졌다. 하락폭 ⟦n(A20["투입금2021전"] - A20["투입금2022후"], 0)⟧%p의 절반가량은 대상 종목 전체가 약해진 탓이고(평균 연 ⟦p(SC["대상평균"][0], 0)⟧ → ⟦p(SC["대상평균"][1], 0)⟧), 나머지는 종목을 고르는 이점이 줄어든 탓이다.</p>
</section>

<section>⟦h2("매매 규칙")⟧
<figure><div class="week"><span>수</span><span>목</span><span>금</span><span>월</span><span>화</span><span>수</span><span>목</span><b style="grid-column:1">확인</b><b style="grid-column:2">매매</b><b style="grid-column:6">확인</b><b style="grid-column:7">매매</b><i style="grid-column:2/8">보유</i></div><figcaption>수요일에 확인하는 경우의 일주일. 장 마감 후 점수를 확인하고 다음 거래일에 매매한다.</figcaption></figure>
⟦tb(["단계", "규칙"], [["확인", "매주 정한 요일의 장이 끝나면 점수를 계산한다. 그날이 휴장이면 그 주의 직전 거래일에, 그 주에 앞선 거래일이 없으면 첫 거래일에 확인한다."], ["매도", "보유 종목의 순위가 하위 50%로 내려갔거나 대상 종목 조건에서 벗어나면 다음 거래일에 모두 판다."], ["매수", "빈자리가 있으면 상위 10% 안에서 순위가 높은 종목부터 산다. 이미 가진 종목과 방금 판 종목은 건너뛴다."], ["매수 금액", f"다음 셋 중 가장 작은 금액: 계좌 평가액 ÷ 종목 수, 20일 평균 거래대금 × {CAP * 100:g}%, 남은 현금"], ["보유", "확인일이 아니면 사고팔지 않는다. 손절, 익절, 비중 조정은 없다."]])⟧
<p><b>금액 계산 예.</b> 계좌가 1,000만원이고 20종목을 운용하면 종목당 목표는 50만원이다. 20일 평균 거래대금이 4억원인 종목은 한도가 40만원이므로 40만원어치만 산다. 거래대금이 10억원이면 한도가 100만원이므로 목표대로 50만원어치를 산다.</p>
<p>2026-12-07의 매수 후보 ⟦SC["후보한도"][0]⟧개는 한도의 중앙값이 ⟦f'{SC["후보한도"][2]:.0f}'⟧만원이다. 100만원 이상 살 수 있는 종목은 ⟦p(SC["후보한도"][4], 0)⟧뿐이어서, 자금이 클수록 종목 수를 늘려야 돈이 놀지 않는다.</p>
</section>

<section>⟦h2("백테스트 방법")⟧
<h3>체결가와 비용</h3>
<p>신호 다음 거래일의 시가, 고가, 저가, 종가를 평균한 가격에 체결된다고 본다. 하루에 나눠 주문했을 때의 평균 가격에 가깝고, 실제 거래 평균가와의 차이는 평균 0.1% 이내다. 여기에 아래 비용을 더한다.</p>
⟦tb(["비용", "살 때", "팔 때"], [["호가 1단위", "1칸 비싸게", "1칸 싸게"], ["추가 여유", "0.1%", "0.1%"], ["수수료", "0.015%", "0.015%"], ["거래세(농어촌특별세 포함)", "없음", "0.15~0.30%, 아래 표"]], "num")⟧
⟦TX⟧
<p>한 번 사고팔 때 드는 비용은 평균 ⟦p(A20["왕복비용"], 2)⟧다. 세율과 호가 단위가 낮아지면서 2022년 이후 평균은 ⟦p(A20["왕복비용2022후"], 2)⟧로 줄었다. 호가 단위는 2023-01-25 개편 전후를 구분해 계산했다.</p>
<h3>특수한 상황</h3>
⟦tb(["상황", "처리"], [["시가가 상한가", "사지 못한 것으로 보고, 그 자리는 다음 확인일까지 비워 둔다"], ["거래정지, 하루 종일 하한가", "팔지 못한 것으로 보고, 다음 확인일에 다시 판단한다"], ["상장폐지", "마지막 종가보다 1% 낮은 가격에 판 것으로 본다"]])⟧
<h3>계좌를 30개 돌리는 이유</h3>
<p>확인 요일 다섯 가지와 난수 여섯 가지를 조합한다. 난수는 매수 후보의 30%를 무작위로 건너뛰는 데 쓴다. 주문을 놓치거나 종목이 조금 달라졌을 때 결과가 얼마나 흔들리는지 보기 위해서다. 자금별, 한도별 표는 난수를 네 가지로 줄여 계좌 20개로 계산했다.</p>
<h3>수치의 정의</h3>
<p>연 수익률은 245거래일을 1년으로 본 복리다. 최대 하락은 계좌마다 구한 가장 큰 하락의 평균이다. 내 주문이 가격을 움직이는 효과와 현금 이자는 계산에 넣지 않았다.</p>
</section>

<section>⟦h2("성과")⟧
<h3>기간별 성과</h3>
<p>2013-01-10에 1,000만원으로 시작한 결과다.</p>
⟦PERF⟧
<p>주식에 들어간 돈만 보면 연 ⟦p(A20["투입금수익"], 0)⟧ 안팎을 벌지만 계좌 전체로는 연 ⟦n(A10["전체"], 0)⟧~⟦p(A20["전체"], 0)⟧에 그친다. 잔고가 커질수록 매수 한도에 자주 걸려 현금이 쌓이기 때문이다.</p>
<figure><div class="leg"><span style="--c:var(--d)">매주 20종목</span><span style="--c:var(--w)">매주 10종목</span></div><div class="box"><svg id="shr" data-h="190" role="img" aria-label="계좌에서 주식이 차지한 비중. 2013년 약 80~90%에서 2022년 이후 20~30% 수준으로 줄었다."></svg></div><figcaption>계좌에서 주식이 차지한 비중. 나머지는 이자 없는 현금이다.</figcaption></figure>
<h3>연도별 수익률</h3>
⟦YEAR⟧
<p>‘대상 종목 평균’은 그날의 대상 종목을 모두 같은 금액씩 들고 있었을 때의 수익률이며 비용을 빼지 않았다. 2025년에는 코스피가 ⟦p(yr["KOSPI"].iloc[-2], 0)⟧ 올랐지만 대상 종목은 평균 ⟦p(SC["대상평균연도"]["2025"], 0)⟧ 올랐다.</p>
<h3>시작 자금과 종목 수</h3>
<p>2019년에 시작했을 때의 연 수익률이다. 굵은 글씨는 같은 기간 코스피(연 ⟦p(KP["후"])⟧)보다 높은 값이다.</p>
⟦MONEY⟧
<p>앞의 표에서 매주 20종목의 2019년 이후 수익률이 ⟦p(A20["후"])⟧로 더 낮은 것은, 2013년에 시작한 계좌가 2019년에는 이미 ⟦won(cur.loc[:"2018-12-31", N20].iloc[-1])⟧으로 커져 있었기 때문이다. 1,000만원, 20종목의 수익률은 확인 요일에 따라 연 ⟦p(g(1000, 20, "후최저요일"))⟧~⟦p(g(1000, 20, "후최고요일"))⟧로 달라진다.</p>
<h3>매수 한도</h3>
<p>2019년에 시작해 매주 10종목을 운용했을 때의 연 수익률이다.</p>
⟦LTAB⟧
<p>한도를 풀수록 수익률이 높게 나오지만 그대로 믿으면 안 된다. 백테스트는 내 주문이 가격을 밀어 올리는 효과를 계산하지 않아서, 한도를 풀수록 실제보다 좋게 나온다. 0.1% 한도에서는 하루 거래대금의 5%를 넘는 매수가 거의 없어 이 오차가 가장 작다.</p>
<h3>지수와의 비교</h3>
<p>매주 20종목 계좌의 수익률에서 지수를 뺀 값이다. 90% 구간과 확률은 월별 초과수익을 3개월씩 묶어 5,000번 다시 뽑아 구했다(블록 부트스트랩).</p>
⟦BTAB⟧
<p>코스닥은 전체 기간에서 이겼다고 볼 수 있지만, 코스피는 그렇게 말하기 어렵다. 2013~2018년에는 코스피를 크게 앞섰으나(연 ⟦p(A20["전"])⟧ 대 ⟦p(KP["전"])⟧) 그 뒤로는 뒤졌고, 소수의 대형주가 지수를 끌어올린 2025년에 차이가 특히 컸다.</p>
<h3>거래의 성격</h3>
⟦tb(["항목", "매주 20종목"], [["사는 종목", f"시가총액 중앙값 {A20['시총중앙']:,.0f}억원, 하루 거래대금 중앙값 {A20['거래대금중앙']:.1f}억원, 코스닥 {A20['코스닥']:.0f}%"], ["한 번에 사는 금액", f"중앙값 {A20['매수액중앙']:.0f}만원. {A20['한도걸림']:.0f}%가 매수 한도에 걸린다"], ["보유 기간", f"중앙값 {A20['보유중앙']:.0f}거래일, 평균 {A20['보유평균']:.0f}거래일"], ["이긴 거래의 비율", p(A20["승률"], 0)], ["거래당 수익률(비용 뺀 값)", f"평균 {sp(A20['거래평균'])}, 중앙값 {sp(A20['거래중앙'])}"], ["이긴 거래와 진 거래의 평균", f"{sp(A20['이익평균'])}, {sp(A20['손실평균'])}"], ["파는 이유", f"순위 하락 {A20['매도_순위']:.0f}%, 거래대금 {MIN_VALUE / 1e8:g}억원 미만 {A20['매도_거래대금']:.0f}%, 종가 {MIN_PRICE:,}원 미만 {A20['매도_가격']:.0f}%"]])⟧
</section>

<section>⟦h2("검증")⟧
<p>계산 자체가 틀리지 않았는지 확인한 결과다. 수익률은 매주 10종목, 1,000만원, 2013년 시작 기준이다.</p>
⟦CHECK⟧
<p>이 점검은 백테스트가 규칙대로 계산됐다는 뜻이지, 앞으로도 같은 수익이 난다는 뜻은 아니다.</p>
</section>

<section>⟦h2("한계와 위험")⟧
<ul class="risk">
<li><b>실제 매매 기록이 없다.</b> 모든 성과는 과거 자료로 계산한 값이다.</li>
<li><b>결과를 보고 고른 설정이 섞여 있다.</b> 종목 수, 매도 기준, 대상 조건은 2019~2026년 성과를 여러 번 본 뒤에 정했다. 실제 성과는 백테스트보다 낮을 가능성이 크다.</li>
<li><b>최근 성과가 약하다.</b> 2022년 이후 5년 가까이 잔고가 ⟦p(A20["누적2022후"], 0)⟧밖에 늘지 않았다. 상위 종목의 초과수익이 더 줄면 비용을 넘지 못할 수 있다.</li>
<li><b>몇 번의 큰 이익에 기댄다.</b> 수익률 상위 5% 거래를 빼면 거래당 평균이 ⟦sp(A20["상위5제외"])⟧로 바뀐다. 마음에 드는 종목만 골라 사면 성과가 크게 달라질 수 있다.</li>
<li><b>급락과 거래정지를 피하지 못한다.</b> 손절 규칙이 없고, 연속 하한가나 거래정지에서는 팔 수도 없다. 백테스트의 큰 손실은 ⟦wv("어스앤에어로스페이스")⟧, ⟦wv("크루셜텍")⟧(둘 다 장기 거래정지), ⟦wv("서울가스")⟧, ⟦wv("선광")⟧, ⟦wv("대한방직")⟧(모두 연속 하한가)이었다. 절반 넘게 잃은 거래는 1,000건에 1건꼴이다.</li>
<li><b>위험 종목을 걸러내지 않는다.</b> 관리종목, 투자경고, 감사의견 자료가 없으므로 주문 전에 직접 확인해야 한다.</li>
<li><b>주문이 늦으면 수익이 줄어든다.</b> 하루만 늦어도 연 수익률이 ⟦n(BIAS.loc["기준", "전체"] - BIAS.loc["신호 지연 1일", "전체"])⟧%p 낮아진다.</li>
</ul></section>

<section>⟦h2("설치와 실행")⟧
<p>Windows 11, Python 3.12.10에서 확인했다. 필요한 패키지는 numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, pyarrow 26.0.1이다. 시세 폴더는 환경 변수 <code>KRX_DATA_DIR</code>로 지정하며, 지정하지 않으면 내 문서 아래 <code>project/quant-krx-data/data</code>를 읽는다.</p>
<pre><code>python build_cache.py                  # 시세를 연도별 파일로 (약 15초)
python prep.py                         # 수정주가와 행렬 (약 10초)
python short_ml.py build 5 10 20       # 지표 약 30초, 학습 약 15분

python ml_final.py money 5             # 시작 자금과 종목 수별 성과. money 대신 limit(매수 한도별), model(학습 표본별)도 가능. 5는 동시 작업 수
python ml_curve.py                     # 계좌 추이 계산
python ml_curve_chart.py               # 그래프 ml_curve.html</code></pre>
<p>시간은 16코어, 32GB PC에서 잰 값이다. 해가 바뀌면 같은 명령이 새해 모델을 자동으로 추가한다. 시세 수집은 이 폴더 밖의 별도 프로그램이 맡고 있고, 지금 자료는 2026-12-07까지다.</p>
<h3>오늘의 매수 후보 보기</h3>
<p>매주 살 종목과 팔 종목을 자동으로 뽑아 주는 프로그램은 아직 없다. 점수를 계산한 뒤 아래 코드를 실행하면 마지막 자료일의 후보와 매수 한도를 순위대로 볼 수 있다.</p>
<pre><code>import numpy as np, ml_account as A

A.load([5, 10, 20])
D, R = A._G["D"], A._G["R"]                    # 시세 행렬, 점수(0~1)
t = D.T - 1                                    # 마지막 자료일
best = [j for j in np.argsort(-np.nan_to_num(R[t])) if R[t, j] > .9]
for j in best[:20]:
    print(D.tickers[j], D.names[j], f"점수 {R[t, j]:.3f}", f"한도 {D.val20[t, j] * A.CAP:,.0f}원")</code></pre>
<h3>설정 바꾸기</h3>
⟦tb(["설정", "위치", "기본값", "바꾼 뒤 할 일"], [["최소 종가, 최소 거래대금", "<code>short_ml.py</code>의 <code>MIN_PRICE</code>, <code>MIN_VALUE</code>", f"{MIN_PRICE:,}원, {MIN_VALUE / 1e8:g}억원", "지표와 학습부터 다시"], ["평균할 모델 수", "<code>short_ml.py</code>의 <code>SEEDS</code>", f"{len(SEEDS)}개", "학습부터 다시"], ["매수 한도, 시작 자금", "<code>ml_account.py</code>의 <code>CAP</code>, <code>MONEY</code>", f"{CAP * 100:g}%, 1,000만원", "성과만 다시"], ["종목 수, 매도 기준, 확인 주기", "<code>ml_account.run</code>의 <code>names</code>, <code>sell</code>, <code>when</code>", "실행할 때 지정", "성과만 다시"]])⟧
</section>

<section>⟦h2("파일 구성")⟧
⟦tb(["파일", "역할"], [["<code>build_cache.py</code>, <code>prep.py</code>", "시세 읽기, 수정주가와 행렬 만들기"], ["<code>engine.py</code>, <code>short_lib.py</code>", "세율, 가격제한폭, 매매 가능 여부 등 공통 계산"], ["<code>short_ml.py</code>", "대상 종목, 지표, 학습, 예측"], ["<code>ml_account.py</code>", "순위와 매매 규칙, 계좌 계산"], ["<code>ml_final.py</code>", "자금, 종목 수, 한도, 모델별 성과 → <code>results_ml_final_*.csv</code>"], ["<code>ml_curve.py</code>, <code>ml_curve_chart.py</code>", "계좌 추이와 그래프 → <code>ml_curve.html</code>, <code>results_ml_yearly.csv</code>"], ["<code>ml_audit.py</code>", "계산 대조, 체결가와 주문 지연 시험 → <code>results_ml_audit_bias.csv</code>"], ["<code>ml_doc_data.py</code>, <code>ml_doc.py</code>", "이 문서의 숫자 계산과 문서 만들기"]])⟧
<p class="note"><code>results_ml_gap*.csv</code>, <code>results_ml_weekday.csv</code>, <code>results_ml_why.csv</code>, <code>results_ml_manual*.csv</code>, <code>results_ml_universe*.csv</code>, <code>results_ml_audit_money*.csv</code>는 모델 평균과 매수 한도를 넣기 전의 연구 기록이라 이 문서의 숫자와 다르다.</p>
</section>

<section>⟦h2("용어")⟧
<dl class="term">
<dt>수정주가</dt><dd>액면분할이나 증자로 가격이 끊긴 부분을 이어 붙인 가격</dd>
<dt>순위 상관</dt><dd>점수 순위와 실제 수익률 순위가 얼마나 같은 방향인지 나타내는 값. 1이면 똑같고 0이면 무관하다. 주식 예측에서는 0.05만 넘어도 쓸 만한 것으로 본다</dd>
<dt>초과수익</dt><dd>비교 대상보다 더 번 수익. 7장에서는 같은 날 대상 종목 평균, 10장에서는 지수와 비교한다</dd>
<dt>회전율</dt><dd>거래대금을 시가총액으로 나눈 값. 높을수록 손바뀜이 잦다</dd>
<dt>호가 단위</dt><dd>주문 가격을 매길 수 있는 최소 간격. 2,000원짜리 주식은 5원이다</dd>
<dt>최대 하락</dt><dd>그때까지의 가장 높은 잔고에서 가장 많이 내려간 비율</dd>
<dt>t값</dt><dd>차이가 우연의 크기에 비해 몇 배인지 나타내는 값. 절댓값이 2를 넘으면 우연으로 보기 어렵다</dd>
</dl></section>
"""

HEAD = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>머신러닝 종목 순위 전략 기술설명서</title><style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#16191d);--ink:light-dark(#1b1f24,#e6e8eb);--sub:light-dark(#59616b,#a2aab4);--line:light-dark(#dde1e6,#31373e);--soft:light-dark(#f4f6f8,#1f2429);--acc:light-dark(#1b63c2,#74aef8);--bad:light-dark(#b92b2c,#ee7374);--tr:light-dark(#c3cad3,#4a525c);--w:light-dark(#257de0,#338ced);--d:light-dark(#f47230,#e76624);--k:light-dark(#00b894,#00a888);--q:light-dark(#f2a600,#d28e05)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}html{scroll-padding-top:20px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.72 Pretendard,"Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif;word-break:keep-all;overflow-wrap:break-word}
.page{display:grid;grid-template-columns:184px minmax(0,860px);gap:64px;justify-content:center;padding:48px 32px 96px}
nav{position:sticky;top:32px;align-self:start;display:grid;gap:1px;font-size:14px;line-height:1.5}nav a{color:var(--sub);text-decoration:none;padding:4px 0}nav a:hover,nav a.on{color:var(--acc)}nav a.on{font-weight:600}a:focus-visible{outline:2px solid var(--acc);outline-offset:3px}
h1{font-size:clamp(28px,4.4vw,38px);line-height:1.25;margin:0 0 14px;letter-spacing:-.02em}h2{font-size:25px;line-height:1.35;margin:72px 0 14px;padding-top:22px;border-top:1px solid var(--line);letter-spacing:-.01em}h3{font-size:18px;line-height:1.45;margin:34px 0 8px}
p{margin:0 0 14px}.lead{font-size:18px;color:var(--sub)}.meta,.note,figcaption{font-size:14px;color:var(--sub);line-height:1.6}ul,ol{margin:0 0 16px;padding-left:22px}li{margin:7px 0}
code{font:.88em/1.5 "Cascadia Mono",Consolas,D2Coding,"Noto Sans KR","Malgun Gothic",monospace;background:var(--soft);border-radius:4px;padding:1px 5px;overflow-wrap:anywhere}pre{background:var(--soft);border-radius:8px;padding:16px 18px;overflow-x:auto;margin:0 0 16px}pre code{background:none;padding:0;font-size:13.5px;line-height:1.75;overflow-wrap:normal;white-space:pre}
.scroll{overflow-x:auto;margin:14px 0 20px}table{border-collapse:collapse;width:100%;font-size:14.5px;line-height:1.55;font-variant-numeric:tabular-nums}th,td{text-align:left;vertical-align:top;padding:9px 16px 9px 0;border-bottom:1px solid var(--line)}thead th{color:var(--sub);font-weight:600;font-size:13.5px;vertical-align:bottom;border-bottom-color:var(--sub)}td:first-child{font-weight:500;min-width:5.5em}section:first-of-type h2{margin-top:36px}th:last-child,td:last-child{padding-right:0}
.num th:not(:first-child),.num td:not(:first-child){text-align:right;white-space:nowrap}.num thead th:not(:first-child){white-space:normal}.num td:first-child{white-space:nowrap}.num td,.num th{padding-left:10px}.num td:first-child,.num th:first-child{padding-left:0}.narrow{max-width:420px}.nw{white-space:nowrap}.neg{color:var(--bad)}
.feat td:nth-child(n+3),.feat thead th:nth-child(n+3){text-align:right;width:13em}.feat td:first-child{width:12.5em}.feat .grp th{background:var(--soft);padding:7px 10px;font-size:13.5px;border-bottom:0}
.key{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin:24px 0 8px;border-block:1px solid var(--line)}.key div{padding:16px 0 14px 20px;border-left:1px solid var(--line)}.key div:first-child{padding-left:0;border-left:0}.key dt{font-size:14px;color:var(--sub)}.key dd{margin:0;font-size:14px;color:var(--sub)}.key dt+dd{font-size:27px;font-weight:700;line-height:1.35;color:var(--ink);letter-spacing:-.02em;white-space:nowrap}
figure{margin:22px 0 26px}figcaption{margin-top:10px}.leg{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;margin-bottom:6px}.leg span::before{content:"";display:inline-block;width:18px;height:3px;border-radius:2px;margin-right:7px;vertical-align:middle;background:var(--c)}.leg .band::before{height:11px;opacity:.22}
.box{position:relative}svg{display:block;width:100%;height:auto;overflow:visible}svg text{font-size:13px;fill:var(--sub)}svg .e{fill:var(--ink);font-weight:600;paint-order:stroke;stroke:var(--bg);stroke-width:4px;stroke-linejoin:round}.g{stroke:var(--line)}.tip{position:absolute;top:6px;pointer-events:none;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px 11px;font-size:13px;white-space:nowrap;box-shadow:0 2px 10px #0002}.tip b{float:right;margin-left:18px;font-variant-numeric:tabular-nums}
.rows{display:grid;gap:6px}.row{display:grid;grid-template-columns:var(--lab) minmax(0,1fr) 4.4em;gap:12px;align-items:center;font-size:14px;line-height:1.3}.row b{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}.trk{position:relative;display:block;height:17px}.trk i{position:absolute;inset-block:0;border-radius:2px;background:var(--w)}.trk i.neg{background:var(--d)}.walk{gap:3px}.walk .row{grid-template-columns:var(--lab) minmax(0,1fr);font-variant-numeric:tabular-nums;font-size:13px}.walk .trk{height:14px}.trk i.tr{background:var(--tr);border-radius:2px 0 0 2px}.trk em{position:absolute;font-style:normal;color:var(--sub);transform:translateX(-50%)}.trk em:first-child{transform:none}.trk em:last-child{transform:translateX(-100%)}
.fun{display:grid;gap:12px}.fun>div{display:grid;grid-template-columns:19em minmax(0,1fr) 3.6em;gap:14px;align-items:center;font-size:14.5px;line-height:1.4}.fun small{display:block;font-size:13px;color:var(--sub)}.fun b{text-align:right;font-variant-numeric:tabular-nums}.fun>div:last-child b{color:var(--acc)}
.steps{list-style:none;padding:0;margin:20px 0;counter-reset:n}.steps li{position:relative;counter-increment:n;margin:0;padding:0 0 22px 48px}.steps li::before{content:counter(n);position:absolute;left:0;top:0;width:28px;height:28px;border-radius:50%;background:var(--acc);color:var(--bg);font-weight:700;font-size:14px;line-height:28px;text-align:center}.steps li:not(:last-child)::after{content:"";position:absolute;left:13.5px;top:32px;bottom:4px;width:1px;background:var(--sub)}.steps p{margin:0}.steps small{font-size:13.5px;color:var(--sub)}
.week{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:6px;text-align:center;font-size:14px;max-width:620px}.week span{color:var(--sub);border-bottom:1px solid var(--line);padding-bottom:4px}.week b{border:1.5px solid var(--acc);border-radius:6px;padding:4px 0;color:var(--acc)}.week i{font-style:normal;background:var(--soft);border-radius:6px;padding:4px 0}
.risk li{margin:12px 0}.term{display:grid;grid-template-columns:8em minmax(0,1fr);gap:10px 20px;margin:0}.term dt{font-weight:600}.term dd{margin:0}
@media(max-width:1020px){.page{display:block;padding:24px max(18px,4vw) 64px}nav{position:static;display:flex;overflow-x:auto;gap:18px;margin-bottom:28px;padding-bottom:8px;border-bottom:1px solid var(--line)}nav a{flex:none}h2{margin-top:52px}}
@media(max-width:620px){.key{grid-template-columns:1fr 1fr}.key div:nth-child(3){padding-left:0;border-left:0}.key div:nth-child(n+3){border-top:1px solid var(--line)}.key dt+dd{font-size:23px}.fun>div{grid-template-columns:minmax(0,1fr) 3.6em}.fun .trk{grid-column:1/-1;grid-row:2;height:10px}.term{grid-template-columns:1fr;gap:2px}.term dd{margin-bottom:10px}.num td{white-space:nowrap}.num td:first-child{white-space:normal}table{font-size:13.5px}td:first-child{min-width:6.5em}.feat td:nth-child(2){min-width:13em}}
@media print{:root{color-scheme:light}@page{size:A4;margin:16mm 15mm}body{font-size:10.5pt;line-height:1.6}.page{display:block;padding:0}nav,.tip{display:none}h2{margin-top:30px;font-size:16pt}h3{font-size:12pt}h2,h3{break-after:avoid}figure,tr,li,.key,pre{break-inside:avoid}table{font-size:9pt}pre code{font-size:8.5pt;white-space:pre-wrap}.scroll{overflow:visible}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
</style></head><body><div class="page"><nav aria-label="목차">"""

ix = np.unique(np.r_[np.arange(0, len(cur), 5), len(cur) - 1]); cv = {"d": cur[N20], "w": cur[N10], "k": cur.KOSPI, "q": cur.KOSDAQ, "lo": cur[N20 + "|lo"], "hi": cur[N20 + "|hi"]}
DATA = json.dumps({"t": [str(x.date()) for x in cur.index[ix]], **{k: [int(round(v * 1000)) for v in x.to_numpy()[ix]] for k, x in cv.items()}, "sd": [int(round(v)) for v in cur[N20 + "|주식"].to_numpy()[ix]], "sw": [int(round(v)) for v in cur[N10 + "|주식"].to_numpy()[ix]]}, separators=(",", ":"))
JS = """</main></div><script>{
const D=DATA,n=D.t.length,N={d:'매주 20종목',w:'매주 10종목',k:'코스피',q:'코스닥'},X0=62,yr=[];D.t.forEach((t,i)=>{if(i&&t.slice(0,4)!==D.t[i-1].slice(0,4))yr.push([i,t.slice(0,4)])});
const won=v=>v.toLocaleString()+'만원',pct=v=>v+'%';
function plot(id,S,y,ticks,fmt,val,band){
  const s=document.getElementById(id),box=s.parentNode,H=+s.dataset.h,B=H-26,tip=document.createElement('div');let W=0;tip.className='tip';tip.hidden=true;box.append(tip);
  const R=()=>W<700?14:176,x=i=>X0+(W-X0-R())*i/(n-1),Y=v=>10+(B-10)*y(v),path=a=>a.map((v,i)=>(i?'L':'M')+x(i).toFixed(1)+' '+Y(v).toFixed(1)).join(''),ks=Object.keys(S);
  const draw=()=>{const w=box.clientWidth;if(!w||w===W)return;W=w;s.setAttribute('viewBox',`0 0 ${W} ${H}`);
    let h=ticks.map(v=>`<line class="g" x1="${X0}" x2="${W-R()}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${X0-8}" y="${Y(v)+4}" text-anchor="end">${fmt(v)}</text>`).join('')+yr.filter((_,i)=>W>=700||i%3==0).map(([i,t])=>`<text x="${x(i)}" y="${H-5}" text-anchor="middle">${t}</text>`).join('');
    if(band)h+=`<path d="${path(D.hi)}${D.lo.map((v,i)=>'L'+x(i).toFixed(1)+' '+Y(v).toFixed(1)).reverse().join('')}Z" fill="var(--d)" opacity=".16"/>`;
    h+=[...ks].reverse().map(k=>`<path d="${path(S[k])}" fill="none" stroke="var(--${k})" stroke-width="${k=='d'?2.3:1.7}" stroke-linejoin="round"/>`).join('');
    if(R()>100){let p=-99;h+=ks.map(k=>[k,S[k][n-1]]).sort((a,b)=>Y(a[1])-Y(b[1])).map(([k,v])=>{p=Math.max(p+18,Y(v)+4);return `<circle cx="${x(n-1)}" cy="${Y(v)}" r="4" fill="var(--${k})" stroke="var(--bg)" stroke-width="2"/><text class="e" x="${x(n-1)+11}" y="${p}">${N[k]} ${val(v)}</text>`}).join('')}
    s.innerHTML=h+`<line id="${id}c" y1="10" y2="${B}" stroke="var(--sub)" visibility="hidden"/>`};
  s.onpointermove=e=>{const i=Math.max(0,Math.min(n-1,Math.round((e.clientX-s.getBoundingClientRect().left-X0)/(W-X0-R())*(n-1)))),c=document.getElementById(id+'c');c.setAttribute('x1',x(i));c.setAttribute('x2',x(i));c.setAttribute('visibility','visible');
    tip.innerHTML=D.t[i]+ks.map(k=>`<div><i style="display:inline-block;width:12px;height:3px;background:var(--${k});vertical-align:middle;margin-right:7px"></i>${N[k]}<b>${val(S[k][i])}</b></div>`).join('');tip.hidden=false;tip.style.left=(x(i)>W/2?x(i)-tip.offsetWidth-14:x(i)+14)+'px'};
  s.onpointerleave=()=>{tip.hidden=true;document.getElementById(id+'c').setAttribute('visibility','hidden')};
  const ro=new ResizeObserver(draw);ro.observe(box);draw()}
const lo=Math.log(700),hi=Math.log(Math.max(...D.hi,...D.k)*1.1);
plot('acc',{d:D.d,w:D.w,k:D.k,q:D.q},v=>1-(Math.log(v)-lo)/(hi-lo),[1000,2000,3000,5000],v=>v.toLocaleString()+'만',won,true);
plot('shr',{d:D.sd,w:D.sw},v=>1-v/100,[0,25,50,75,100],pct,pct,false);
const L=[...document.querySelectorAll('nav a')],io=new IntersectionObserver(es=>{for(const e of es)if(e.isIntersecting)L.forEach(a=>a.classList.toggle('on',a.hash==='#'+e.target.id))},{rootMargin:'0px 0px -75% 0px'});document.querySelectorAll('h2').forEach(h=>io.observe(h));
}</script></body></html>
"""

if __name__ == "__main__":
    out = re.sub(r"⟦(.+?)⟧", lambda m: str(eval(m[1], globals())), BODY, flags=re.S); assert "⟦" not in out and "nan" not in re.sub(r"<pre>.*?</pre>", "", out, flags=re.S)
    doc = HEAD + NAV + "</nav><main>" + out + JS.replace("DATA", DATA); open("ml_tech_doc.html", "w", encoding="utf-8").write(doc); print(len(doc) // 1024, "KB", len(html.unescape(re.sub(r"<[^>]+>", "", out)).split()), "어절")
