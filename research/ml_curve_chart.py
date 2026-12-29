"""ml_curve.py가 저장한 계좌 추이를 그래프(ml_curve.html)와 연도별 수익률 표(results_ml_yearly.csv)로 만든다. 1,000만원으로 시작한 잔고."""
import _root
import json

import numpy as np
import pandas as pd

from build_cache import CACHE
from ml_account import CAP
from short_ml import MIN_PRICE, MIN_VALUE, SEEDS

d = pd.read_parquet(CACHE / "ml_curve.parquet"); g = lambda n: np.exp(np.log(d[[c for c in d if c.startswith(n + "|")]]).mean(axis=1)) * 1000
o = pd.DataFrame({"w": g("매주 10종목(50)"), "f": g("매주 10종목(30)"), "d": g("매일 20종목"), "k": d.KOSPI * 1000, "q": d.KOSDAQ * 1000, "sh": d["주식비중 매주 10종목(50)"]})
al = d[[c for c in d if c.startswith("매주 10종목(50)|")]] * 1000; o["lo"], o["hi"] = al.min(axis=1), al.max(axis=1)
y = o[["w", "f", "d", "k", "q"]].resample("YE").last(); r = (y / y.shift(1).fillna(1000.) - 1) * 100
q = r.rename(columns=dict(w="매주10종목_하위50%매도", f="매주10종목_하위30%매도", d="매일20종목_하위50%매도", k="코스피", q="코스닥")); q.index = q.index.year; q.index.name = "연도"; q.round(1).to_csv("results_ml_yearly.csv", encoding="utf-8-sig")
rows = "".join(f"<tr><td>{t.year}{'(12/7)' if t.year == 2026 else ''}</td>" + "".join(f"<td>{y.loc[t, c]:,.0f}<small class={'n' if r.loc[t, c] < 0 else 'p'}>{r.loc[t, c]:+.0f}%</small></td>" for c in y) + "</tr>" for t in y.index)
data = json.dumps({"t": [str(x.date()) for x in o.index], **{c: [int(round(v)) for v in o[c]] for c in ("w", "d", "k", "q", "lo", "hi", "sh")}}, separators=(",", ":"))
H = """<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>계좌 추이</title><style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#191919);--ink:light-dark(#191919,#efefef);--sub:light-dark(#666,#9c9c9c);--grid:light-dark(#e6e6e6,#333);--w:light-dark(#257de0,#338ced);--d:light-dark(#f47230,#e76624);--k:light-dark(#00b894,#00a888);--q:light-dark(#f2a600,#d28e05)}
*{box-sizing:border-box}body{margin:0 auto;max-width:1160px;padding:28px 24px;background:var(--bg);color:var(--ink);font:15px/1.55 "Malgun Gothic","Apple SD Gothic Neo",sans-serif}
h1{font-size:28px;line-height:1.25;margin:0 0 6px}h2{font-size:18px;margin:30px 0 2px}p{margin:0;color:var(--sub)}
svg{display:block;width:100%;overflow:visible}svg text{font-size:13px;fill:var(--sub)}svg .e{fill:var(--ink);font-weight:600;paint-order:stroke;stroke:var(--bg);stroke-width:4px;stroke-linejoin:round}.g{stroke:var(--grid)}
.leg{display:flex;flex-wrap:wrap;gap:4px 20px;margin:10px 0 4px}.leg span::before{content:"";display:inline-block;width:18px;height:3px;border-radius:2px;margin-right:7px;vertical-align:middle;background:var(--c)}.leg .band::before{height:11px;opacity:.2}
.box{position:relative}.tip{position:absolute;top:8px;pointer-events:none;background:var(--bg);border:1px solid var(--grid);border-radius:6px;padding:8px 11px;font-size:13px;white-space:nowrap;box-shadow:0 2px 10px #0002}.tip b{float:right;margin-left:18px;font-variant-numeric:tabular-nums}
.sc{overflow-x:auto}table{border-collapse:collapse;width:100%;margin-top:10px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px 10px;border-bottom:1px solid var(--grid);white-space:nowrap}th{font-weight:600;color:var(--sub);font-size:13px}th:first-child,td:first-child{text-align:left}td small{display:inline-block;width:52px;font-size:13px;color:var(--sub)}td small.n{color:light-dark(#c22f30,#eb6263)}td:nth-child(2){font-weight:600}
</style></head><body>
<h1>백테스트에서 1,000만원은 매주 10종목 방식으로 WEND만원, 매일 20종목 방식으로 DEND만원이 됐습니다</h1>
<p>2013-01-10 ~ 2026-12-07, 비용과 세금을 뺀 잔고입니다(지수는 비용 없음). 모델 MODELS개의 점수를 평균해 고르고, 한 종목은 20일 평균 거래대금의 CAPPCT%까지만 삽니다. 남은 돈은 이자 없는 현금으로 둡니다. 유니버스는 종가 PRICE원 이상, 거래대금 VALUE억원 이상입니다. 전략 선은 확인하는 요일과 종목 선택을 달리한 계좌(매주 30개, 매일 12개)의 평균입니다. 세로축은 같은 간격이 같은 배수입니다(로그 눈금).</p>
<div class="leg"><span style="--c:var(--w)">매주 10종목 (하위 50%면 매도)</span><span class="band" style="--c:var(--w)">매주 10종목의 범위(계좌 30개)</span><span style="--c:var(--d)">매일 20종목 (하위 50%면 매도)</span><span style="--c:var(--k)">코스피</span><span style="--c:var(--q)">코스닥</span></div>
<div class="box"><svg id="a" height="430" role="img" aria-label="계좌 잔고 추이. 값은 아래 연말 표에 있습니다."></svg></div>
<h2>고점 대비 하락률</h2><p>그때까지의 가장 높은 잔고에서 얼마나 내려와 있는지입니다.</p>
<div class="leg"><span style="--c:var(--w)">매주 10종목 (하위 50%면 매도)</span><span style="--c:var(--k)">코스피</span></div>
<div class="box"><svg id="b" height="230" role="img" aria-label="고점 대비 하락률 추이"></svg></div>
<h2>주식에 들어간 돈의 비중</h2><p>매주 10종목 방식에서 매수 한도 때문에 나머지는 현금으로 남습니다. 계좌가 커질수록 비중이 줄어듭니다.</p>
<div class="box"><svg id="c" height="180" role="img" aria-label="주식 비중 추이"></svg></div>
<h2>연말 잔고와 그해 수익률</h2><p>단위 만원</p>
<div class="sc"><table><thead><tr><th>연도</th><th>매주 10종목(하위 50% 매도)</th><th>매주 10종목(하위 30% 매도)</th><th>매일 20종목</th><th>코스피</th><th>코스닥</th></tr></thead><tbody>ROWS</tbody></table></div>
<script>{
const D=DATA,n=D.t.length,N={w:'매주 10종목',d:'매일 20종목',k:'코스피',q:'코스닥'},won=v=>v>=1e4?(v/1e4).toFixed(1).replace('.0','')+'억원':v.toLocaleString()+'만원';
const dd=a=>{let m=0;return a.map(v=>(m=Math.max(m,v),(v/m-1)*100))},DD={w:dd(D.w),k:dd(D.k)};
const X0=66,yr=[];D.t.forEach((t,i)=>{if(i&&t.slice(0,4)!==D.t[i-1].slice(0,4))yr.push([i,t.slice(0,4)])});
function plot(id,S,y,ticks,fmt,band,marks,val){
  const s=document.getElementById(id),box=s.parentNode;let tip=box.querySelector('.tip');if(!tip){tip=document.createElement('div');tip.className='tip';tip.hidden=true;box.append(tip)}
  const draw=()=>{const W=s.clientWidth,H=s.clientHeight,R=W<700?16:170,B=H-26,x=i=>X0+(W-X0-R)*i/(n-1),Y=v=>10+(B-10)*y(v),path=a=>a.map((v,i)=>(i?'L':'M')+x(i).toFixed(1)+' '+Y(v).toFixed(1)).join('');
    let h=ticks.map(v=>`<line class="g" x1="${X0}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${X0-8}" y="${Y(v)+4}" text-anchor="end">${fmt(v)}</text>`).join('')+yr.filter((_,i)=>W>=700||i%3==0).map(([i,t])=>`<text x="${x(i)}" y="${H-6}" text-anchor="middle">${t}</text>`).join('');
    if(band)h+=`<path d="${path(D.hi)}${D.lo.map((v,i)=>[x(i),Y(v)]).reverse().map(p=>'L'+p[0].toFixed(1)+' '+p[1].toFixed(1)).join('')}Z" fill="var(--w)" opacity=".14"/>`;
    const ks=Object.keys(S).reverse();h+=ks.map(k=>`<path d="${path(S[k])}" fill="none" stroke="var(--${k})" stroke-width="${k=='w'?2.4:1.8}" stroke-linejoin="round"/>`).join('');
    if(R>100&&!marks)h+=ks.map(k=>`<circle cx="${x(n-1)}" cy="${Y(S[k][n-1])}" r="4.5" fill="var(--${k})" stroke="var(--bg)" stroke-width="2"/>`+`<text class="e" x="${x(n-1)+11}" y="${Y(S[k][n-1])+4}">${N[k]} ${val(S[k][n-1])}</text>`).join('');
    if(marks)h+=ks.map(k=>{const m=S[k].indexOf(Math.min(...S[k])),l=x(m)>W-R-60;return `<circle cx="${x(m)}" cy="${Y(S[k][m])}" r="4.5" fill="var(--${k})" stroke="var(--bg)" stroke-width="2"/><text class="e" x="${x(m)+(l?-10:10)}" y="${Y(S[k][m])+5}" text-anchor="${l?'end':'start'}">${W<700?val(S[k][m]):`${N[k]} ${val(S[k][m])} (${D.t[m]})`}</text>`}).join('');
    s.innerHTML=h+`<line id="${id}c" y1="10" y2="${B}" stroke="var(--sub)" visibility="hidden"/>`;
    s.onpointermove=e=>{const i=Math.max(0,Math.min(n-1,Math.round((e.clientX-s.getBoundingClientRect().left-X0)/(W-X0-R)*(n-1)))),c=document.getElementById(id+'c');c.setAttribute('x1',x(i));c.setAttribute('x2',x(i));c.setAttribute('visibility','visible');
      tip.innerHTML=D.t[i]+Object.keys(S).map(k=>`<div><i style="display:inline-block;width:12px;height:3px;background:var(--${k});vertical-align:middle;margin-right:7px"></i>${N[k]}<b>${val(S[k][i])}</b></div>`).join('')+(band?`<div>매주 10종목 범위<b>${won(D.lo[i])} ~ ${won(D.hi[i])}</b></div>`:'');tip.hidden=false;tip.style.left=(x(i)>W/2?x(i)-tip.offsetWidth-14:x(i)+14)+'px'};
    s.onpointerleave=()=>{tip.hidden=true;document.getElementById(id+'c').setAttribute('visibility','hidden')}};
  const ro=new ResizeObserver(draw);ro.observe(s)}
const lo=Math.log(700),hi=Math.log(Math.max(...D.hi,...D.d,...D.w,...D.k,...D.q)*1.12);
plot('a',{d:D.d,w:D.w,k:D.k,q:D.q},v=>1-(Math.log(v)-lo)/(hi-lo),[1000,2000,3000,5000,10000,20000].filter(v=>v<Math.exp(hi)&&(v!=3000||hi<Math.log(9000))),v=>v>=1e4?v/1e4+'억':v.toLocaleString()+'만',true,false,won);
plot('b',DD,v=>-v/60,[0,-20,-40,-60],v=>v+'%',false,true,v=>Math.round(v)+'%');
plot('c',{w:D.sh},v=>1-v/100,[0,25,50,75,100],v=>v+'%',false,false,v=>Math.round(v)+'%');
}</script></body></html>"""
open("ml_curve.html", "w", encoding="utf-8").write(H.replace("MODELS", str(len(SEEDS))).replace("CAPPCT", f"{CAP * 100:g}").replace("PRICE", f"{MIN_PRICE:,}").replace("VALUE", f"{MIN_VALUE / 1e8:g}").replace("WEND", f"{y.w.iloc[-1]:,.0f}").replace("DEND", f"{y.d.iloc[-1]:,.0f}").replace("ROWS", rows).replace("DATA", data)); print(y.round(0).iloc[-1].to_dict(), len(data) // 1024, "KB")
