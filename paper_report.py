"""모의 운용 기록(state.json)을 보고서(report.html)와 표(trades.csv, equity.csv)로 옮기고 화면에 요약한다. 기록 자체는 바꾸지 않는다."""
import json
from html import escape

import numpy as np
import pandas as pd

NAMES = ("기본 모델", "3일 유지 돌파")
INDEX = {"KOSPI": "코스피", "KOSDAQ": "코스닥"}
man = lambda v: f"{v / 1e4:,.1f}만원"
pct = lambda v: f"{v * 100:+.1f}%" if abs(v) >= .0005 else "0.0%"


def summary(st):
    """계좌와 지수의 성적. 반환: {이름: {항목: 글자}}, 날짜별 수익률(%)"""
    e = st["잔고"]; o = {}; curve = {}
    for n in (*NAMES, *INDEX):
        v = np.array([x[n][0] if n in NAMES else x[n] for x in e], float); curve[n] = (v / v[0] - 1) * 100
        o[n] = {"수익률": pct(v[-1] / v[0] - 1), "최대 하락": pct((v / np.maximum.accumulate(v) - 1).min())}
        if n in INDEX: continue
        t, c, k = e[-1][n]; done = [x for x in st["주문"] if x["전략"] == n and x["결과"] == "체결"]; r = [x["수익률"] for x in done if x["구분"] == "매도"]
        o[n] |= {"계좌 총액": man(t), "주식 비중": f"{(1 - c / t) * 100:.0f}%", "보유 종목": f"{k}개", "끝난 거래": f"{len(r)}건", "이긴 거래": f"{np.mean([x > 0 for x in r]) * 100:.0f}%" if r else "-", "끝난 거래 평균": pct(np.mean(r)) if r else "-", "낸 비용과 세금": man(sum(x["비용"] for x in done))}
    return o, curve


def pending(st, n): return [o for o in st["주문"] if o["전략"] == n and o["결과"] is None]


def why(o): return o["이유"] + (f', {o["미룸"]}일째 못 팖' if o.get("미룸") else "")


def wait_text(st, n):
    if n == NAMES[0]: return "낼 주문이 없습니다. 이번 주 마지막 거래일의 종가로 다시 정합니다." if st["계좌"][n]["결정일"] != st["처리일"] else "바꿀 종목이 없습니다."
    return "낼 주문이 없습니다. 이날 조건에 맞는 새 종목과 보유일이 찬 종목이 없습니다."


def table(head, rows, cls=""):
    return f'<div class="sc"><table class="{cls}"><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead><tbody>{"".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)}</tbody></table></div>'


def stock(o): return f'{escape(o["종목"])} <small>{o["코드"]}</small>'


def sign(v): return f'<span class="{"n" if v <= -.0005 else "p"}">{pct(v)}</span>'


def two(f): return '<div class="two">' + "".join(f'<section><h3 style="--c:var(--{k})">{n}</h3>{f(n)}</section>' for k, n in zip("ab", NAMES)) + "</div>"


def orders_html(st, n):
    o = pending(st, n)
    return table(("구분", "종목", "주수", "기준가", "금액", "이유"), [(f'<b class="{"s" if x["구분"] == "매도" else "b"}">{x["구분"]}</b>', stock(x), f'{x["주문주수"]:,}', f'{x["기준가"]:,}원', man(x["주문주수"] * x["기준가"]), why(x)) for x in o], "l2") if o else f"<p>{wait_text(st, n)}</p>"


def hold_html(st, n):
    h = sorted(st["계좌"][n]["보유"].items(), key=lambda x: -x[1]["평가"] / x[1]["금액"]); days = [x["날짜"] for x in st["잔고"]]
    return table(("종목", "매수일", "보유일", "주수", "매수 금액", "지금 평가", "수익률"), [(stock(p | {"코드": c}), p["매수일"], f'{len(days) - days.index(p["매수일"])}일', f'{p["지금주수"]:,}', man(p["금액"]), man(p["평가"]), sign(p["평가"] / p["금액"] - 1)) for c, p in h]) if h else "<p>보유한 종목이 없습니다.</p>"


def week_html(st):
    d = pd.DataFrame(st["주문"])
    if not len(d): return "<p>아직 고른 종목이 없습니다.</p>"
    d["주"] = pd.to_datetime(d.결정일).dt.to_period("W"); d["미룸"] = d["미룸"].fillna(0).astype(int) if "미룸" in d else 0; rows = []
    def cell(x):
        r = []
        for s in ("매수", "매도"):
            y = x[x.구분 == s]
            if len(y): r.append(f'<div><b class="{"s" if s == "매도" else "b"}">{s}</b> ' + ", ".join(escape(v.종목) + ("" if v.결과 == "체결" else f' <small>{v.결과 or (f"{v.미룸}일째 못 팖" if v.미룸 else "주문 전")}</small>') for v in y.itertuples()) + "</div>")
        return "".join(r) or "-"
    for w, x in sorted(d.groupby("주"), key=lambda z: z[0], reverse=True): rows.append((f"{w.start_time:%Y-%m-%d} 주", *(cell(x[x.전략 == n]) for n in NAMES)))
    return table(("결정한 주", *NAMES), rows, "wk")


def closed_html(st, n):
    o = [x for x in st["주문"] if x["전략"] == n and x["구분"] == "매도" and x["결과"] == "체결"][::-1]
    return table(("종목", "매수일", "매도일", "수익률", "손익", "이유"), [(stock(x), x["매수일"], x["체결일"], sign(x["수익률"]), man(x["손익"]), x["이유"]) for x in o[:200]]) if o else "<p>아직 끝난 거래가 없습니다.</p>"


def write(st, out, notes=(), old=False):
    """old: 시세가 밀려 있어 '다음 거래일'이 이미 지난 날인 경우."""
    s, curve = summary(st); day = st["처리일"]; n_day = len(st["잔고"]) - 1; late = [o for o in st["주문"] if o["결과"] and not o["제때"]]; done = [o for o in st["주문"] if o["결과"]]; miss = [o for o in done if o["결과"] != "체결"]
    keys = ["계좌 총액", "수익률", "최대 하락", "주식 비중", "보유 종목", "끝난 거래", "이긴 거래", "끝난 거래 평균", "낸 비용과 세금"]; heads = [*NAMES, *INDEX.values()]
    perf = table(("", *heads), [(k, *(s[n].get(k, "") for n in s)) for k in keys]); data = json.dumps(dict(t=[x["날짜"] for x in st["잔고"]], **{k: [round(float(v), 2) for v in curve[n]] for k, n in zip("abkq", curve)}), separators=(",", ":"))
    chart = f'<div class="leg">{"".join(f"<span style=--c:var(--{k})>{h}</span>" for k, h in zip("abkq", heads))}</div><div class="box"><svg id="ch" height="340" role="img" aria-label="시작일 대비 수익률 추이. 마지막 값은 위의 성적 표에 있습니다."></svg></div>' if n_day else "<p>다음 거래일의 시세가 들어오면 그래프가 그려집니다.</p>"
    lateness = f"체결된 주문과 체결되지 않은 주문 {len(done)}건 가운데 {len(late)}건은 체결일 아침 9시가 지난 뒤에 기록됐습니다. 규칙이 고정돼 있어 계산은 같지만, 실제로 그날 주문할 수는 없었던 기록입니다." if done else "아직 체결된 주문이 없습니다."
    body = f"""<h1>모의 운용: 기본 모델 {s[NAMES[0]]["계좌 총액"]}, 3일 유지 돌파 {s[NAMES[1]]["계좌 총액"]}</h1>
<p>{st["시작일"]}에 각각 {man(st["규칙"]["시작자금"])}으로 시작해 {day}까지 {n_day}거래일을 처리했습니다.</p>{"".join(f'<p class="note">{escape(x)}</p>' for x in notes)}
<h2>{"이미 지난 날의 주문" if old else "다음 거래일에 낼 주문"}</h2><p>{day} 종가로 정했습니다. {"시세를 갱신하면 그다음 거래일에 체결된 것으로 계산합니다. 지금 실제 주문에 쓰지 마세요." if old else "매도를 먼저 하고, 기준가는 그날 종가입니다."}</p>{two(lambda n: orders_html(st, n))}
<h2>성적</h2><p>수수료, 세금, 체결 비용을 뺀 값입니다. 지수에는 비용이 없고, 양쪽 모두 배당은 넣지 않았습니다.</p>{perf}
<h2>시작일 대비 수익률</h2>{chart}
<h2>보유 종목</h2>{two(lambda n: hold_html(st, n))}
<h2>매주 고른 종목</h2>{week_html(st)}
<h2>끝난 거래</h2>{two(lambda n: closed_html(st, n))}
<h2>기록 방식</h2><ul><li>결정한 다음 거래일의 평균 가격(시가·고가·저가·종가의 평균)에 사고판 것으로 봅니다. 호가 1단위와 0.1%를 더 불리하게 잡았습니다.</li><li>한 종목은 계좌의 {st["규칙"]["종목수"]}분의 1과 20일 평균 거래대금의 {st["규칙"]["매수한도"] * 100:g}% 가운데 작은 금액까지, 1주 단위로 삽니다.</li><li>기본 모델은 매주 마지막 거래일에, 3일 유지 돌파는 매일 종목을 정합니다. 돌파 종목이 빈자리보다 많으면 날짜로 고정된 순서로 추첨합니다.</li><li>{lateness}</li>{f"<li>거래정지나 상한가 등으로 체결하지 못한 주문은 {len(miss)}건입니다.</li>" if miss else ""}</ul>"""
    (out / "report.html").write_text(PAGE.replace("BODY", body).replace("DATA", data), encoding="utf-8"); held = []
    t = pd.DataFrame(st["주문"]); q = pd.DataFrame([{"날짜": x["날짜"], **{f"{n} {k}": v for n in NAMES for k, v in zip(("총액", "현금", "종목수"), x[n])}, "코스피": x["KOSPI"], "코스닥": x["KOSDAQ"]} for x in st["잔고"]])
    for f, d in (("trades.csv", t), ("equity.csv", q)):
        try: d.to_csv(out / f, index=False, encoding="utf-8-sig")
        except PermissionError: held.append(f)
    print(f"\n{st['시작일']} 시작, {day}까지 {n_day}거래일 처리")
    for n in NAMES:
        v = s[n]; print(f"\n[{n}] {v['계좌 총액']} ({v['수익률']}), 주식 {v['주식 비중']}, {v['보유 종목']} 보유"); o = pending(st, n)
        if not o: print("  " + wait_text(st, n))
        elif old: print(f"  아래는 {day} 다음 거래일의 주문이라 이미 지났습니다. 지금 실제 주문에 쓰지 마세요.")
        for x in o: print(f"  {x['구분']} {x['종목']}({x['코드']}) {x['주문주수']:,}주, 기준가 {x['기준가']:,}원, {why(x)}")
    print(f"\n같은 기간 코스피 {s['KOSPI']['수익률']}, 코스닥 {s['KOSDAQ']['수익률']}")
    for x in notes: print("주의:", x)
    if held: print(f"주의: {', '.join(held)}이 다른 프로그램에 열려 있어 새로 쓰지 못했습니다. 기록은 저장됐으니 닫고 다시 실행하면 됩니다.")
    print("보고서:", out / "report.html")


PAGE = """<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>모의 운용</title><style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#191919);--ink:light-dark(#191919,#efefef);--sub:light-dark(#666,#9c9c9c);--grid:light-dark(#e6e6e6,#333);--a:light-dark(#257de0,#338ced);--b:light-dark(#f47230,#e76624);--k:light-dark(#00b894,#00a888);--q:light-dark(#f2a600,#d28e05);--neg:light-dark(#c22f30,#eb6263)}
*{box-sizing:border-box}body{margin:0 auto;max-width:1280px;padding:28px 24px 60px;background:var(--bg);color:var(--ink);font:15px/1.55 "Malgun Gothic","Apple SD Gothic Neo",sans-serif}
h1{font-size:26px;line-height:1.3;margin:0 0 6px}h2{font-size:19px;margin:36px 0 2px}h3{font-size:16px;margin:12px 0 0}h3::before{content:"";display:inline-block;width:12px;height:12px;border-radius:3px;background:var(--c);margin-right:8px;vertical-align:-1px}p,ul{margin:0;color:var(--sub)}ul{padding-left:20px}
.note{margin-top:10px;padding:8px 12px;border:1px solid var(--grid);border-left:4px solid var(--neg);color:var(--ink)}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:8px 32px}.two>section{min-width:0}
.sc{overflow-x:auto}table{border-collapse:collapse;width:100%;margin-top:8px;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--grid);white-space:nowrap;vertical-align:top}th{font-weight:600;color:var(--sub);font-size:13px}th:first-child,td:first-child,.l2 th:nth-child(2),.l2 td:nth-child(2){text-align:left}
.wk th,.wk td{text-align:left;white-space:normal}.wk td:first-child{white-space:nowrap}.wk td+td{width:44%}small{color:var(--sub);font-size:12px}b.s{color:var(--neg)}.n{color:var(--neg)}
svg{display:block;width:100%;overflow:visible}svg text{font-size:13px;fill:var(--sub)}svg .e{fill:var(--ink);font-weight:600;paint-order:stroke;stroke:var(--bg);stroke-width:4px;stroke-linejoin:round}.g{stroke:var(--grid)}
.leg{display:flex;flex-wrap:wrap;gap:4px 20px;margin:10px 0 4px}.leg span::before{content:"";display:inline-block;width:18px;height:3px;border-radius:2px;margin-right:7px;vertical-align:middle;background:var(--c)}
.box{position:relative}.tip{position:absolute;top:8px;pointer-events:none;background:var(--bg);border:1px solid var(--grid);border-radius:6px;padding:8px 11px;font-size:13px;white-space:nowrap;box-shadow:0 2px 10px #0002}.tip b{float:right;margin-left:18px;font-variant-numeric:tabular-nums}
</style></head><body>BODY
<script>{
const D=DATA,s=document.getElementById('ch');if(s){
const N={a:'기본 모델',b:'3일 유지 돌파',k:'코스피',q:'코스닥'},K=Object.keys(N),n=D.t.length,all=K.flatMap(k=>D[k]),f=v=>Math.abs(v)<.05?'0.0%':(v>0?'+':'')+v.toFixed(1)+'%';
let lo=Math.min(...all),hi=Math.max(...all);const st=[.5,1,2,5,10,20,50,100,200].find(x=>(hi-lo)/x<=6)||500;lo=Math.floor(lo/st)*st;hi=Math.ceil(hi/st)*st;if(lo===hi)hi+=st;
const tk=[];for(let v=lo;v<=hi+1e-9;v+=st)tk.push(+v.toFixed(2));const tip=document.createElement('div');tip.className='tip';tip.hidden=true;s.parentNode.append(tip);
new ResizeObserver(()=>{const W=s.clientWidth,H=s.clientHeight,X0=58,wide=W>=700,R=wide?170:14,B=H-26,x=i=>X0+(W-X0-R)*i/(n-1),Y=v=>10+(B-10)*(hi-v)/(hi-lo);
let h=tk.map(v=>`<line class="g" x1="${X0}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${X0-8}" y="${Y(v)+4}" text-anchor="end">${v}%</text>`).join('');
const m=Math.min(n-1,wide?6:2);for(let q=0;q<=m;q++){const i=Math.round((n-1)*q/m);h+=`<text x="${x(i)}" y="${H-6}" text-anchor="${q?q===m?'end':'middle':'start'}">${D.t[i]}</text>`}
h+=K.slice().reverse().map(k=>`<path d="${D[k].map((v,i)=>(i?'L':'M')+x(i).toFixed(1)+' '+Y(v).toFixed(1)).join('')}" fill="none" stroke="var(--${k})" stroke-width="${k<'c'?2.4:1.8}" stroke-linejoin="round"/>`).join('');
if(wide){const L=K.map(k=>({k,v:D[k][n-1],y:Y(D[k][n-1])})).sort((p,q)=>p.y-q.y);L.forEach((l,i)=>{l.z=i?Math.max(l.y,L[i-1].z+18):l.y});const over=L[3].z-B;if(over>0){L[3].z-=over;for(let i=2;i>=0;i--)L[i].z=Math.min(L[i].z,L[i+1].z-18)}
h+=L.map(l=>`<circle cx="${x(n-1)}" cy="${l.y}" r="4.5" fill="var(--${l.k})" stroke="var(--bg)" stroke-width="2"/><text class="e" x="${x(n-1)+11}" y="${l.z+4}">${N[l.k]} ${f(l.v)}</text>`).join('')}
s.innerHTML=h+`<line id="cx" y1="10" y2="${B}" stroke="var(--sub)" visibility="hidden"/>`;const c=document.getElementById('cx');
s.onpointermove=e=>{const i=Math.max(0,Math.min(n-1,Math.round((e.clientX-s.getBoundingClientRect().left-X0)/(W-X0-R)*(n-1))));c.setAttribute('x1',x(i));c.setAttribute('x2',x(i));c.setAttribute('visibility','visible');tip.innerHTML=D.t[i]+K.map(k=>`<div><i style="display:inline-block;width:12px;height:3px;background:var(--${k});vertical-align:middle;margin-right:7px"></i>${N[k]}<b>${f(D[k][i])}</b></div>`).join('');tip.hidden=false;tip.style.left=(x(i)>W/2?x(i)-tip.offsetWidth-14:x(i)+14)+'px'};
s.onpointerleave=()=>{tip.hidden=true;c.setAttribute('visibility','hidden')}}).observe(s)}
}</script></body></html>"""
