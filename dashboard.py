"""확정 전략의 대시보드. 주문 목록, 보유 종목, 매수 신호, 성과, 거래 기록을 한 화면에 모은 account/dashboard.html을 만든다.

  python orders.py            주문 목록을 만들고 대시보드도 새로 만들어 연다. 날마다 쓰는 명령이다
  python dashboard.py         저장된 목록으로 대시보드만 다시 만들어 연다
  python dashboard.py data    성과 숫자(results/dashboard_data.json)를 다시 만든다. 전략을 바꾸고 docs/final3_doc_data.py까지 돌린 뒤에 실행한다

주문 목록: account/orders_날짜.json(orders.py가 저장한다). 하나도 없으면 results/dashboard_example.json의 예시를 보여 준다.
내 계좌가 들어 있으므로 account/ 안에만 만든다. 이 폴더는 저장소에 올라가지 않는다. 인터넷에 연결하지 않아도 열린다.
"""
import json
import sys
import webbrowser
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ACCOUNT, RESULTS = HERE / "account", HERE / "results"
DATA, EXAMPLE, TRADES = RESULTS / "dashboard_data.json", RESULTS / "dashboard_example.json", RESULTS / "final3_trades.csv"


def data():
    """성과 숫자. 규칙의 숫자를 흔든 계좌 200개로 구하며, 설명서의 성과 표와 같다."""
    import numpy as np
    import final_strategy3 as F
    from build_cache import CACHE
    from engine import stats
    D = F.Data(); E = np.load(CACHE / "final3_doc_curves.npz")["흔듦 3차"]; a = D.day(F.PERIODS["전체"][0]); ix = D.dates[a:a + E.shape[1]]; r = lambda v, n=2: round(float(v), n)
    c = pd.DataFrame({"s": np.median(E, 0), "lo": np.quantile(E, .1, 0), "hi": np.quantile(E, .9, 0)}, ix)
    for k, m in (("kq", "KOSDAQ"), ("kp", "KOSPI")): x = D.index[m].reindex(ix).ffill(); c[k] = x / x.iloc[0]
    w = c.iloc[sorted({0, len(c) - 1, *c.reset_index(drop=True).groupby(ix.to_period("W")).tail(1).index})]                       # 한 주의 마지막 거래일만 남긴다
    T = pd.read_csv(RESULTS / "results_final3_shake.csv", index_col=[0, 1], encoding="utf-8-sig").loc["3차"]; P = []
    for p, n in (("전체", "2013~26 전체"), ("2013-18", "2013~18"), ("2019-26", "2019~26"), ("2022-26", "2022~26")):
        q, i = T.loc[p], {m: stats(D.index[m].loc[F.PERIODS[p][0]:F.PERIODS[p][1]]) for m in ("KOSDAQ", "KOSPI")}
        P.append(dict(name=n, s=r(q.연수익), lo=r(q.하위10), hi=r(q.상위10), mdd=r(q.최대하락), kq=r(i["KOSDAQ"]["CAGR"]), kqd=r(i["KOSDAQ"]["MDD"]), kp=r(i["KOSPI"]["CAGR"]), kpd=r(i["KOSPI"]["MDD"])))
    y = pd.DataFrame(E.T, ix).resample("YE").last(); y = ((y / y.shift(1).fillna(1.) - 1) * 100).mean(axis=1); I = pd.read_csv(RESULTS / "results_final3_years.csv", index_col=0, encoding="utf-8-sig")
    o = dict(until=str(ix[-1].date()), curve=dict(d=[str(d.date()) for d in w.index], **{k: [r(v, 3) for v in w[k]] for k in w}), periods=P, years=[dict(y=int(d.year), s=r(v), kq=r(I.KOSDAQ[d.year]), kp=r(I.KOSPI[d.year])) for d, v in y.items()], hold=r(T.loc["전체", "보유일"], 0), week=r(T.loc["전체", "주당매수"]))
    DATA.write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8"); print(DATA, len(w), "주", P)


def build(lists=None, out=None):
    """대시보드를 만들고 그 위치를 돌려준다. lists: 보여 줄 주문 목록. 없으면 저장된 목록 전부."""
    if lists is None: lists = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(ACCOUNT.glob("orders_*.json"), reverse=True)]
    if not lists: lists = [json.loads(EXAMPLE.read_text(encoding="utf-8")) | dict(example=True)]
    t = pd.read_csv(TRADES, dtype={"종목코드": str}, encoding="utf-8-sig").sort_values(["매수일", "종목코드"], ascending=False)
    rows = [[None if v != v else v for v in x] for x in t[["종목코드", "종목명", "매수일", "매도일", "보유거래일", "매수가", "수익률%", "살 때 점수", "팔 때 점수", "바꿔 산 종목"]].astype(object).values.tolist()]
    X = json.dumps(dict(lists=lists, perf=json.loads(DATA.read_text(encoding="utf-8")), trades=rows), ensure_ascii=False).replace("<", "\\u003c")
    out = out or ACCOUNT / "dashboard.html"; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(PAGE.replace("/*DATA*/", X), encoding="utf-8"); return out


PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex"><title>코스닥 250일 돌파 전략 대시보드</title>
<style>
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--line:rgba(11,11,11,.1);--s:#257de0;--kq:#f47230;--kp:#00b894;--track:#cce3fd;--buy:#c22f30;--buybg:#fdeeee;--sell:#1b64be;--sellbg:#eaf3fd;--warnbg:#fff4d9;--warn:#fbb315;--hover:rgba(11,11,11,.04)}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--line:rgba(255,255,255,.1);--s:#338ced;--kq:#e76624;--kp:#00a888;--track:#0e3d7e;--buy:#ff9a9a;--buybg:#3a1e1f;--sell:#9dc8f7;--sellbg:#14293f;--warnbg:#3a2f14;--hover:rgba(255,255,255,.05)}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:60px}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI","Malgun Gothic","Apple SD Gothic Neo",sans-serif;word-break:keep-all}
header,main{max-width:1120px;margin:0 auto;padding:0 20px}header{padding-top:28px}h1{font-size:22px;margin:0}h2{font-size:18px;margin:0}h3{font-size:15px;margin:0 0 10px}p{margin:0}.sub{color:var(--ink2);font-size:14px}
nav{position:sticky;top:0;z-index:5;background:var(--page);border-bottom:1px solid var(--line);margin-top:14px}nav div{max-width:1120px;margin:0 auto;padding:0 20px;display:flex;gap:22px;overflow-x:auto}nav a{padding:11px 0;color:var(--ink2);text-decoration:none;white-space:nowrap;font-size:14px}nav a:hover{color:var(--ink)}
section{padding:26px 0 8px}.head{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;justify-content:space-between;margin-bottom:14px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:14px;min-width:0}
select,input[type=search],button{font:inherit;font-size:14px;color:var(--ink);background:var(--card);border:1px solid var(--axis);border-radius:7px;padding:6px 10px}button{cursor:pointer}button:hover{background:var(--hover)}:focus-visible{outline:2px solid var(--s);outline-offset:2px}
.tiles{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:14px}.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:13px 16px;min-width:0}.tile span{display:block;color:var(--ink2);font-size:13px}.tile b{font-size:20px;font-weight:600;white-space:nowrap}
.note{border-radius:10px;padding:12px 16px;margin-bottom:14px;background:var(--warnbg);display:flex;gap:10px}.note:before{content:"!";flex:none;width:20px;height:20px;margin-top:2px;border-radius:50%;background:var(--warn);color:#0b0b0b;font-weight:700;font-size:13px;line-height:20px;text-align:center}
.ord{display:grid;grid-template-columns:28px 1fr 1fr 210px;gap:14px;padding:16px 0;border-top:1px solid var(--grid)}.ord:first-child{border-top:0;padding-top:0}.ord:last-child{padding-bottom:0}.no{font-weight:600;color:var(--ink2);font-size:17px}.ord .nm{font-size:16px;font-weight:600}.code{color:var(--ink2);font-size:13px;font-weight:400;margin-left:5px}.big{font-size:17px;font-weight:600}
.tag{display:inline-block;border-radius:5px;padding:1px 8px;font-size:13px;font-weight:600;margin-right:8px}.tag.b{background:var(--buybg);color:var(--buy)}.tag.s{background:var(--sellbg);color:var(--sell)}.tag.n{background:var(--hover);color:var(--ink2)}.stop label{display:inline-flex;gap:6px;align-items:center;margin-top:6px;font-size:14px;cursor:pointer}.off{color:var(--ink2)}.why{grid-column:3/-1}
.cmd{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:16px;padding-top:14px;border-top:1px solid var(--grid)}code{font:13.5px/1.5 Consolas,ui-monospace,monospace;background:var(--hover);border-radius:5px;padding:4px 9px;overflow-wrap:anywhere}ul{margin:0;padding-left:19px}li{margin:3px 0}
.two{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:14px;align-items:start}.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th{color:var(--ink2);font-weight:500;font-size:13px;text-align:left;white-space:nowrap}th,td{padding:8px 10px;border-bottom:1px solid var(--grid)}tr:last-child td{border-bottom:0}td{white-space:nowrap}.r{text-align:right;font-variant-numeric:tabular-nums}th:first-child,td:first-child{padding-left:0}th:last-child,td:last-child{padding-right:0}tbody tr:hover{background:var(--hover)}
.score{display:flex;align-items:center;gap:8px}.score i{display:block;width:64px;height:6px;border-radius:3px;background:var(--track);overflow:hidden}.score i:before{content:"";display:block;height:100%;width:var(--v);background:var(--s);border-radius:3px}.score b{width:36px;text-align:right;font-weight:500;font-variant-numeric:tabular-nums}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;color:var(--ink2);margin-bottom:6px}.legend span{display:inline-flex;align-items:center;gap:7px}.legend i{width:16px;height:2px;border-radius:1px}.legend i.box{width:10px;height:10px;border-radius:2px}.legend i.band{height:10px;border-radius:2px;opacity:.18}
.plot{position:relative}svg{display:block;width:100%;overflow:visible}svg text{fill:var(--ink2);font-size:12px;font-variant-numeric:tabular-nums}svg text.end{fill:var(--ink);font-weight:600}.tip{position:absolute;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:8px;padding:8px 11px;font-size:13px;box-shadow:0 4px 14px rgba(0,0,0,.14);white-space:nowrap;z-index:3}.tip div{display:flex;align-items:center;gap:7px}.tip i{width:12px;height:2px}.tip b{min-width:52px;text-align:right}.tip em{font-style:normal;color:var(--ink2)}
details{margin-top:12px}summary{cursor:pointer;color:var(--ink2);font-size:14px}details .wrap{margin-top:8px}.filters{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}.more{margin-top:12px}footer{color:var(--ink2);font-size:13px;padding:10px 0 40px}[hidden]{display:none!important}
@media (max-width:900px){.tiles{grid-template-columns:repeat(2,1fr)}.two{grid-template-columns:minmax(0,1fr)}.ord{grid-template-columns:24px 1fr}.ord>*{grid-column:2}.ord .no{grid-column:1;grid-row:1}}
@media (max-width:480px){.score i{display:none}th,td{padding:8px 7px}header,main,nav div{padding-left:14px;padding-right:14px}.tile{padding:11px 12px}.tile b{font-size:17px}.card{padding:14px}}
</style></head><body>
<header><h1>코스닥 250일 돌파 전략</h1><p class="sub" id="made"></p></header>
<nav><div><a href="#orders">주문 목록</a><a href="#stocks">보유 종목과 신호</a><a href="#perf">전략 성과</a><a href="#trades">거래 기록</a></div></nav>
<main>
<section id="orders"><div class="head"><div><h2 id="otitle"></h2><p class="sub" id="osub"></p></div><label id="pick">시세 기준일 <select id="day"></select></label></div><div id="notes"></div><div class="tiles" id="tiles"></div><div class="card" id="todo"></div><div class="card" id="check"></div></section>
<section id="stocks"><div class="head"><div><h2>보유 종목과 매수 신호</h2><p class="sub" id="rule"></p></div></div><div class="two"><div class="card"><h3 id="htitle"></h3><div class="wrap" id="held"></div></div><div class="card"><h3 id="stitle"></h3><div class="wrap" id="signals"></div></div></div></section>
<section id="perf"><div class="head"><div><h2>전략 성과</h2><p class="sub" id="psub"></p></div></div>
<div class="card"><h3>기간별 연 수익률과 최대 하락</h3><div class="wrap" id="periods"></div></div>
<div class="card"><h3>처음 넣은 돈이 몇 배가 됐는가</h3><div class="legend" id="l1"></div><div class="plot" id="curve"></div><p class="sub">세로축은 한 칸의 비율이 같은 로그 눈금입니다. 진한 선은 계좌 200개의 중앙값입니다.</p></div>
<div class="card"><h3>해마다의 수익률</h3><div class="legend" id="l2"></div><div class="plot" id="years"></div><details><summary>표로 보기</summary><div class="wrap" id="ytable"></div></details></div></section>
<section id="trades"><div class="head"><div><h2>거래 기록</h2><p class="sub">백테스트에서 신호를 하나도 놓치지 않은 계좌 한 개의 거래입니다. 내 실제 거래가 아닙니다.</p></div></div>
<div class="card"><div class="filters"><label>산 해 <select id="ty"></select></label><input type="search" id="tq" placeholder="종목명이나 코드" aria-label="종목명이나 코드로 찾기"><span class="sub" id="tsum" aria-live="polite"></span></div><div class="wrap" id="ttable"></div><button class="more" id="tmore">더 보기</button></div></section>
<footer id="foot"></footer></main>
<script type="application/json" id="data">/*DATA*/</script>
<script>
"use strict";
const X=JSON.parse(document.getElementById("data").textContent),P=X.perf,$=i=>document.getElementById(i);
const h=(t,a,...c)=>{const e=document.createElement(t);for(const k in a||{})k==="class"?e.className=a[k]:k==="style"?e.style.cssText=a[k]:k.startsWith("on")?e.addEventListener(k.slice(2),a[k]):e.setAttribute(k,a[k]);e.append(...c.flat().filter(x=>x!=null&&x!==false));return e};
const g=(t,a,s)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);if(s!=null)e.textContent=s;return e};
const num=v=>v.toLocaleString("ko-KR"),won=v=>num(v)+"원",pct=(v,n=1)=>(v<0?"−":"")+Math.abs(v).toFixed(n)+"%",sgn=(v,n=1)=>(v>0?"+":"")+pct(v,n),put=(e,...c)=>e.replaceChildren(...c.flat().filter(x=>x!=null&&x!==false));
const stock=x=>h("span",{class:"nm"},x.name,h("span",{class:"code"},x.code)),score=v=>h("div",{class:"score"},h("b",{},v+"점"),h("i",{style:`--v:${v}%`}));
const table=(head,rows)=>h("table",{},h("thead",{},h("tr",{},head.map(([t,r])=>h("th",{class:r?"r":""},t)))),h("tbody",{},rows.map(x=>h("tr",{},x.map((v,i)=>h("td",{class:head[i][1]?"r":""},v))))));

// 주문 목록
const kst=new Date().toLocaleDateString("sv-SE",{timeZone:"Asia/Seoul"}),prev=(()=>{const d=new Date(kst+"T00:00:00Z");do d.setUTCDate(d.getUTCDate()-1);while([0,6].includes(d.getUTCDay()));return d.toISOString().slice(0,10)})();
function orders(V){
  const real=!V.example&&!V.test,old=real&&V.day<prev,act=V.todo.filter(x=>["사기","교체","팔기만","팔기"].includes(x.what)),out=new Set(V.skip);
  $("otitle").textContent=V.example?"주문 목록 예시":"종가 주문 목록";$("osub").textContent=`${V.day} 종가까지의 시세로 만들었습니다. 그다음 거래일 15:20~15:30에 주문합니다.`;
  $("made").textContent=V.example?"아직 만든 주문 목록이 없습니다":`${V.made}에 만듦`;
  put($("notes"),V.example&&h("div",{class:"note"},h("p",{},"예시입니다. 이대로 주문하지 마세요. 백테스트 계좌를 1억원으로 옮겨 만든 목록입니다. ",h("code",{},"python orders.py"),"를 실행하면 이 자리에 내 주문 목록이 나옵니다.")),V.test&&h("div",{class:"note"},h("p",{},"날짜를 정해 만든 시험용 목록입니다. 이대로 주문하지 마세요.")),
    old&&h("div",{class:"note"},h("p",{},`지난 목록일 수 있습니다. ${V.day} 뒤로 장이 열린 날이 있다면, 시세를 새로 받은 뒤 `,h("code",{},"python orders.py"),"를 다시 실행하세요.")),(V.warn||[]).map(w=>h("div",{class:"note"},h("p",{},w))),V.held.length>V.rule.slots&&h("div",{class:"note"},h("p",{},`보유 종목이 ${V.rule.slots}개보다 많습니다. 이 전략으로 산 종목만 적었는지 확인하세요.`)));
  put($("tiles"),[["내 계좌",V.total],["주식 "+V.held.length+"종목",V.stock],["현금",V.cash],["한 종목에 넣는 돈",V.amount],["모두 체결된 뒤 현금",V.after]].map(([a,b])=>h("div",{class:"tile"},h("span",{},a),h("b",{},won(b)))));
  const why={"하지 않음":"사거나 팔 수 없다고 적은 종목이 있거나 빈자리가 없어 뺐습니다.","현금 부족":"살 현금이 모자랍니다.","1주 값이 더 비쌈":"넣을 금액이 1주 값보다 적습니다."},cmd=h("code",{}),box=h("div",{class:"cmd",hidden:""},h("span",{},"멈춘 종목을 빼고 다시 계산하는 명령"),cmd,h("button",{type:"button",onclick:async e=>{const b=e.currentTarget;try{await navigator.clipboard.writeText(cmd.textContent)}catch{getSelection().selectAllChildren(cmd);document.execCommand("copy")}b.textContent="복사됨";setTimeout(()=>b.textContent="복사",1500)}},"복사"));
  const flip=c=>e=>{e.target.checked?out.add(c):out.delete(c);cmd.textContent="python orders.py --skip "+[...out].join(" ");box.hidden=out.size===V.skip.length};
  put($("todo"),V.todo.map((x,i)=>{const b=x.buy,s=x.sell,go=act.includes(x),only=x.what==="팔기만",quit=x.what==="팔기";
    if(!go&&!b)return h("div",{class:"ord off"},h("div",{class:"no"},i+1),h("div",{},h("span",{class:"tag n"},x.what),stock(s)),h("div",{class:"why"},"팔 수 없다고 적은 종목입니다. 팔 수 있는 날에 다시 팝니다."));
    if(!go)return h("div",{class:"ord off"},h("div",{class:"no"},i+1),h("div",{},h("span",{class:"tag n"},x.what),stock(b)),h("div",{class:"why"},why[x.what],s&&` ${s.name}도 팔지 않습니다.`));
    return h("div",{class:"ord"},h("div",{class:"no"},i+1),
      s?h("div",{},h("span",{class:"tag s"},"팔기"),stock(s),h("div",{class:"big"},num(s.shares)+"주 모두"),h("div",{class:"sub"},quit?`종가 ${won(s.price)}`:`5일 평균 ${s.score}점${s.below?", 250일선 아래":""}, 종가 ${won(s.price)}`)):h("div",{class:"off"},"빈자리에 삽니다"),
      quit?h("div",{class:"why"},`점수가 ${V.rule.dry}거래일 내내 없습니다(${s.why}). 살 종목이 없어도 팝니다.`,real&&!old&&h("div",{class:"stop"},h("label",{},h("input",{type:"checkbox",onchange:flip(s.code)}),"팔 수 없음"))):
      only?h("div",{class:"off"},h("span",{class:"tag n"},"사지 않음"),stock(b),h("div",{},"현금이 모자라 팔기만 합니다. 빈자리는 다음 신호로 채웁니다.")):h("div",{},h("span",{class:"tag b"},"사기"),stock(b),h("div",{class:"big"},won(x.money)+"어치"),h("div",{class:"sub"},`${b.score}점, 종가 ${won(b.price)}이면 ${num(b.shares)}주`),x.part&&h("div",{class:"sub"},"현금이 모자라 남은 만큼만 삽니다.")),
      !quit&&h("div",{class:"stop"},b.stop&&[h("div",{class:"sub"},"멈춤 가격"),h("div",{class:"big"},won(b.stop))],h("div",{class:"sub"},`${only?b.name+(b.stop?"의 ":": "):""}${b.stop?"시가가 이보다 높으면":"상한가이거나 거래정지이면"} ${only?"팔지 않습니다":s?"둘 다 하지 않습니다":"사지 않습니다"}`),real&&!old&&h("label",{},h("input",{type:"checkbox",onchange:flip(b.code)}),"멈췄음")))}),
    !V.todo.length&&h("p",{},h("b",{},"할 일이 없습니다. "),!V.signals.length?"새 매수 신호가 없습니다.":V.signals[0].low?`새 매수 신호의 점수가 모두 ${V.rule.low}점보다 낮습니다.`:!V.weak?"거래할 수 있는 보유 종목이 없습니다.":`가장 좋은 신호는 ${V.signals[0].name} ${V.signals[0].score}점, 가장 약한 보유 종목은 ${V.weak.name} ${V.weak.score}점입니다. ${V.weak.below?"250일선 아래로 내려간 종목이라 신호의 점수가 더 높기만 하면 바꿉니다.":V.rule.swap+"점 넘게 차이가 나야 바꿉니다."}`),box);
  $("check").hidden=!act.length;put($("check"),h("h3",{},"주문 전에 확인할 것"),h("ul",{},[`살 종목: ${V.rule.gap?`시가 등락률이 +${V.rule.gap}%를 넘었거나, `:""}상한가이거나 거래정지이면 멈춥니다.`,"팔 종목: 하한가이거나, 거래정지이거나, 매도 가능 수량이 없으면 멈춥니다. 짝지은 종목도 사지 않습니다.","주수는 살 금액을 동시호가의 예상 체결가로 나눠 정합니다.","체결된 뒤에는 account/holdings.csv를 실제 체결 내용으로 고칩니다."].map(t=>h("li",{},t))));
  const plan={};for(const x of V.todo){if(x.buy)plan[x.buy.code]=["사기","교체"].includes(x.what)?["b","사기"]:["n",x.what==="팔기만"?"사지 않음":x.what];if(x.sell&&["교체","팔기만","팔기"].includes(x.what))plan[x.sell.code]=["s","팔기"]}
  const tag=c=>plan[c]&&h("span",{class:"tag "+plan[c][0],style:"margin:0 0 0 8px"},plan[c][1]);
  $("rule").textContent=`${V.rule.slots}종목을 다 채운 뒤에는, 신호의 점수가 가장 약한 보유 종목보다 ${V.rule.swap}점 넘게 높을 때만 바꿉니다. 종가가 250일선 아래로 내려간 종목은 신호의 점수가 더 높기만 하면 바꿉니다. ${V.rule.low}점보다 낮은 신호는 빈자리가 있어도 사지 않습니다. 점수는 20일 평균 거래대금 3억원, 주가 1,000원 이상인 종목에만 있습니다. 없는 날은 50점으로 넣고, ${V.rule.dry}거래일 내내 없으면 팝니다.`;$("htitle").textContent=`보유 종목 ${V.held.length}개, 약한 순`;put($("held"),V.held.length?table([["5일 평균 점수"],["종목"],["주수",1],["종가",1],["평가액",1]],V.held.map(x=>[score(x.score),h("span",{},x.name,h("span",{class:"code"},x.code),tag(x.code),x.none>0&&h("div",{class:"sub"},`점수 없음 ${x.none}일째, ${x.why}`),x.below&&h("div",{class:"sub"},"250일선 아래")),num(x.shares),won(x.price),won(x.value)])):h("p",{class:"sub"},"없습니다."));
  $("stitle").textContent=`새 매수 신호 ${V.signals.length}개, 점수순`;put($("signals"),V.signals.length?table([["점수"],["종목"],["종가",1]],V.signals.map(x=>[score(x.score),h("span",{},x.name,h("span",{class:"code"},x.code),tag(x.code),x.low&&h("div",{class:"sub"},`${V.rule.low}점보다 낮아 사지 않음`)),won(x.price)])):h("p",{class:"sub"},"없습니다."));
}
X.lists.forEach((V,i)=>$("day").append(h("option",{value:i},V.day)));$("pick").hidden=X.lists.length<2;$("day").onchange=e=>orders(X.lists[e.target.value]);orders(X.lists[0]);

// 성과
$("psub").textContent=`백테스트입니다. 2013-01-10 ~ ${P.until}, 비용을 뺀 값이고 실제 매매 기록이 아닙니다. 규칙의 숫자를 조금씩 흔든 계좌 200개로 구했습니다.`;
put($("periods"),table([["기간"],["전략",1],["계좌의 80%가 든 범위",1],["전략 최대 하락",1],["코스닥",1],["코스닥 최대 하락",1],["코스피",1],["코스피 최대 하락",1]],P.periods.map(p=>[p.name,h("b",{},pct(p.s)),`${pct(p.lo,0)} ~ ${pct(p.hi,0)}`,pct(p.mdd,0),pct(p.kq),pct(p.kqd,0),pct(p.kp),pct(p.kpd,0)])));
const S=[["s","전략"],["kq","코스닥"],["kp","코스피"]],col=k=>`var(--${k})`;
put($("l1"),S.map(([k,n])=>h("span",{},h("i",{style:`background:${col(k)}`}),n)),h("span",{},h("i",{class:"band",style:`background:${col("s")}`}),"계좌의 80%가 든 범위"));put($("l2"),S.slice(0,2).map(([k,n])=>h("span",{},h("i",{class:"box",style:`background:${col(k)}`}),n)));
function tip(box,x,w,title,rows){const t=h("div",{class:"tip"},h("div",{},h("em",{},title)),rows.map(([k,v,n])=>h("div",{},h("i",{style:k?`background:${col(k)}`:""}),h("b",{},v),h("em",{},n))));box.querySelector(".tip")?.remove();box.append(t);t.style.top="8px";t.style.left=Math.max(0,x+t.offsetWidth+20>w?x-t.offsetWidth-12:x+12)+"px"}
function curve(){
  const box=$("curve"),W=box.clientWidth,H=W<600?280:340,m={l:42,r:58,t:10,b:26},C=P.curve,n=C.d.length,T=C.d.map(d=>Date.parse(d)),lo=Math.log(.5),hi=Math.log(Math.max(...C.hi)*1.08);
  const x=i=>m.l+(T[i]-T[0])/(T[n-1]-T[0])*(W-m.l-m.r),y=v=>m.t+(hi-Math.log(v))/(hi-lo)*(H-m.t-m.b),path=(a,k="M")=>a.map((v,i)=>(i?"L":k)+x(i).toFixed(1)+" "+y(v).toFixed(1)).join("");
  const s=g("svg",{viewBox:`0 0 ${W} ${H}`,height:H,tabindex:0,role:"img","aria-label":`처음 넣은 돈의 배수. ${P.until}에 전략 ${C.s[n-1].toFixed(1)}배, 코스피 ${C.kp[n-1].toFixed(1)}배, 코스닥 ${C.kq[n-1].toFixed(1)}배`});
  for(const v of [.5,1,2,5,10,20])if(Math.log(v)<=hi){s.append(g("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v),stroke:v===1?"var(--axis)":"var(--grid)"}),g("text",{x:m.l-8,y:y(v)+4,"text-anchor":"end"},v+"배"))}
  for(let Y=2014,z=W<600?4:2;Y<=2026;Y+=z)s.append(g("text",{x:m.l+(Date.parse(Y+"-01-01")-T[0])/(T[n-1]-T[0])*(W-m.l-m.r),y:H-6,"text-anchor":"middle"},Y));
  s.append(g("path",{d:path(C.hi)+C.lo.map((v,i)=>[v,i]).reverse().map(([v,i])=>"L"+x(i).toFixed(1)+" "+y(v).toFixed(1)).join("")+"Z",fill:col("s"),opacity:.12}));
  for(const [k] of [...S].reverse())s.append(g("path",{d:path(C[k]),fill:"none",stroke:col(k),"stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round"}),g("circle",{cx:x(n-1),cy:y(C[k][n-1]),r:4,fill:col(k),stroke:"var(--card)","stroke-width":2}),g("text",{class:"end",x:x(n-1)+9,y:y(C[k][n-1])+4},C[k][n-1].toFixed(1)+"배"));
  const L=g("line",{y1:m.t,y2:H-m.b,stroke:"var(--axis)",visibility:"hidden"}),dots=S.map(([k])=>g("circle",{r:4,fill:col(k),stroke:"var(--card)","stroke-width":2,visibility:"hidden"}));s.append(L,...dots);let at=n-1;
  const show=i=>{at=Math.max(0,Math.min(n-1,i));const X0=x(at);L.setAttribute("x1",X0);L.setAttribute("x2",X0);L.setAttribute("visibility","visible");S.forEach(([k],q)=>{dots[q].setAttribute("cx",X0);dots[q].setAttribute("cy",y(C[k][at]));dots[q].setAttribute("visibility","visible")});tip(box,X0,W,C.d[at],[...S.map(([k,t])=>[k,C[k][at].toFixed(2)+"배",t]),["",`${C.lo[at].toFixed(1)}~${C.hi[at].toFixed(1)}배`,"계좌의 80%"]])},hide=()=>{L.setAttribute("visibility","hidden");dots.forEach(d=>d.setAttribute("visibility","hidden"));box.querySelector(".tip")?.remove()};
  s.addEventListener("pointermove",e=>{const r=s.getBoundingClientRect(),t=T[0]+(e.clientX-r.left-m.l)/(W-m.l-m.r)*(T[n-1]-T[0]);let a=0,b=n-1;while(b-a>1){const c=a+b>>1;T[c]<t?a=c:b=c}show(t-T[a]<T[b]-t?a:b)});s.addEventListener("pointerleave",hide);s.addEventListener("blur",hide);s.addEventListener("focus",()=>s.matches(":focus-visible")&&show(at));s.addEventListener("keydown",e=>{const d={ArrowLeft:-4,ArrowRight:4}[e.key];if(d){e.preventDefault();show(at+d)}});box.replaceChildren(s);
}
function years(){
  const box=$("years"),W=box.clientWidth,H=W<600?240:280,m={l:44,r:4,t:22,b:26},R=P.years,all=R.flatMap(r=>[r.s,r.kq]),hi=Math.ceil(Math.max(...all)/20)*20,lo=Math.floor(Math.min(...all)/20)*20,y=v=>m.t+(hi-v)/(hi-lo)*(H-m.t-m.b),bw=(W-m.l-m.r)/R.length,w=Math.min(18,bw*.36);
  const s=g("svg",{viewBox:`0 0 ${W} ${H}`,height:H,role:"group","aria-label":"해마다의 전략과 코스닥 수익률. 값은 아래 표에도 있습니다"});
  for(let v=lo;v<=hi;v+=20)s.append(g("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v),stroke:v?"var(--grid)":"var(--axis)"}),g("text",{x:m.l-8,y:y(v)+4,"text-anchor":"end"},pct(v,0)));
  const bar=(x,v,k)=>{const a=y(0),b=y(v),d=Math.sign(b-a),q=Math.min(4,Math.abs(b-a));return g("path",{d:`M${x} ${a}V${b-d*q}Q${x} ${b} ${x+q} ${b}H${x+w-q}Q${x+w} ${b} ${x+w} ${b-d*q}V${a}Z`,fill:col(k)})};
  R.forEach((r,i)=>{const c=m.l+bw*(i+.5),e=g("g",{tabindex:0,role:"img","aria-label":`${r.y}년 전략 ${sgn(r.s)}, 코스닥 ${sgn(r.kq)}, 코스피 ${sgn(r.kp)}`}),bg=g("rect",{x:c-bw/2,y:m.t-14,width:bw,height:H-m.t-m.b+14,fill:"var(--hover)",opacity:0});
    e.append(bg,bar(c-w-1,r.s,"s"),bar(c+1,r.kq,"kq"));if(bw>=44)e.append(g("text",{class:"end",x:c-w/2-1,y:r.s<0?y(r.s)+15:y(r.s)-6,"text-anchor":"middle"},r.s.toFixed(0).replace("-","−")));if(bw>=34||i%2===0||W<340)e.append(g("text",{x:c,y:H-6,"text-anchor":"middle"},bw<34?"’"+String(r.y).slice(2):r.y));
    const on=()=>{bg.setAttribute("opacity",1);tip(box,c+w,W,r.y+"년"+(i===R.length-1?` (${P.until.slice(5).replace("-","월 ")}일까지)`:""),[["s",sgn(r.s),"전략"],["kq",sgn(r.kq),"코스닥"],["kp",sgn(r.kp),"코스피"]])},off=()=>{bg.setAttribute("opacity",0);box.querySelector(".tip")?.remove()};
    e.addEventListener("pointerenter",on);e.addEventListener("pointerleave",off);e.addEventListener("focus",()=>e.matches(":focus-visible")&&on());e.addEventListener("blur",off);s.append(e)});box.replaceChildren(s);
}
put($("ytable"),table([["연도"],["전략",1],["코스닥",1],["코스피",1]],[...P.years].reverse().map(r=>[String(r.y),sgn(r.s),sgn(r.kq),sgn(r.kp)])));
let seen=0;new ResizeObserver(()=>{const w=$("curve").clientWidth;if(w&&w!==seen){seen=w;curve();years()}}).observe($("curve"));

// 거래 기록
let size=20;put($("ty"),h("option",{value:""},"전체"),[...new Set(X.trades.map(t=>t[2].slice(0,4)))].map(y=>h("option",{},y)));
function trades(){
  const y=$("ty").value,q=$("tq").value.trim().toLowerCase(),R=X.trades.filter(t=>t[2].startsWith(y)&&(!q||t[0].includes(q)||t[1].toLowerCase().includes(q)||(t[9]||"").toLowerCase().includes(q))),n=R.length;
  $("tsum").textContent=n?`${num(n)}건, 이익 난 거래 ${(R.filter(t=>t[6]>0).length/n*100).toFixed(0)}%, 평균 ${sgn(R.reduce((a,t)=>a+t[6],0)/n)}`:"찾는 거래가 없습니다";
  put($("ttable"),n&&table([["종목"],["산 날"],["판 날"],["보유 거래일",1],["산 가격",1],["수익률",1],["살 때 점수",1],["팔 때 점수",1],["바꿔 산 종목"]],R.slice(0,size).map(t=>[h("span",{},t[1],h("span",{class:"code"},t[0])),t[2],t[3]==="보유중"?"보유 중":t[3],num(t[4]),won(t[5]),sgn(t[6]),t[7]==null?"":t[7].toFixed(0),t[8]==null?"":t[8].toFixed(0),t[9]||""])));
  $("tmore").hidden=n<=size;$("tmore").textContent=`더 보기 (${num(Math.max(n-size,0))}건 남음)`;
}
$("ty").onchange=$("tq").oninput=()=>{size=20;trades()};$("tmore").onclick=()=>{size+=100;trades()};trades();
$("foot").textContent="이 화면은 내 컴퓨터에만 있는 파일입니다. 계좌 정보가 들어 있으니 다른 사람에게 보내지 마세요.";
</script></body></html>
"""

if __name__ == "__main__":
    if sys.argv[1:] == ["data"]: data()
    else: f = build(); print(f"대시보드: {f}"); webbrowser.open(f.as_uri())
