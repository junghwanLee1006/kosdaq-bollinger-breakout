"""확정 전략(final_strategy3.py)의 대시보드. 스트림릿 앱이다(streamlit, plotly가 있어야 한다).

  dashboard.cmd를 두 번 누르거나 python -m streamlit run dashboard.py    브라우저로 연다(http://127.0.0.1:8510). 이 컴퓨터에서만 열린다
  python orders.py                                                       주문 목록을 만들고 이 화면을 연다. 화면의 단추로 만들어도 같다

주문 목록: account/orders_날짜.json(orders.py가 저장한다). 하나도 없으면 results/dashboard_example.json의 예시를 보여 준다.
내 계좌: account/holdings.csv. '내 계좌' 탭에서 고친다. account/는 저장소에 올라가지 않는다.
성과 자료: cache/dashboard.npz와 .json. 전략을 바꾸면 python dashboard_data.py로 다시 만든다. 거래 기록과 규칙 비교는 results/의 표를 읽는다.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
ACCOUNT, RESULTS, CACHE = HERE / "account", HERE / "results", HERE / "cache"
YEAR, ME, KQ, KP = 245, "전략", "코스닥", "코스피"
PLOT = dict(displayModeBar=False)
st.set_page_config("KOSDAQ Bollinger Breakout", ":material/candlestick_chart:", "wide")
DARK = st.context.theme.type == "dark"
C = dict(me="#4F8FF0", band="rgba(79,143,240,.20)", index="#94A3B8", other="#14A394", mid="#E8772E", up="#34D399", down="#F87171", buy="#F87171", sell="#60A5FA", ink="#F1F5F9", sub="#94A3B8", grid="#1F2A3D", axis="#475569", bg="#0B1120", on="#0B1120", soft="#56657D") if DARK else \
    dict(me="#1D4ED8", band="rgba(29,78,216,.13)", index="#64748B", other="#0F9D8A", mid="#EA580C", up="#047857", down="#B91C1C", buy="#B91C1C", sell="#1D4ED8", ink="#0F172A", sub="#64748B", grid="#E9EEF5", axis="#94A3B8", bg="#FFFFFF", on="#FFFFFF", soft="#CBD5E1")
st.html("""<style>
.block-container{max-width:1240px;padding-top:3.2rem;padding-bottom:4rem} html{word-break:keep-all}
[data-testid=stMetricValue]{font-size:1.75rem;font-variant-numeric:tabular-nums} [data-testid=stMetricLabel] p{font-size:.93rem}
@media (max-width:640px){.block-container{padding-left:1rem;padding-right:1rem}[data-testid=stMetricValue]{font-size:1.45rem}}
</style>""")


# ---------------------------------------------------------------- 자료
@st.cache_resource(show_spinner=False)
def curves(stamp):
    """날짜, 계좌 200개의 자산(처음 = 1), 지수."""
    z = np.load(CACHE / "dashboard.npz"); return pd.to_datetime(z["days"]), z["accounts"].astype(float), {KQ: z["KOSDAQ"], KP: z["KOSPI"]}


@st.cache_data(show_spinner=False)
def facts(stamp): return json.loads((CACHE / "dashboard.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def table(name, stamp, **kw): return pd.read_csv(RESULTS / name, encoding="utf-8-sig", **kw)


def stamp(f): return f.stat().st_mtime if f.exists() else 0


def trades():
    t = table("final3_trades.csv", stamp(RESULTS / "final3_trades.csv"), dtype={"종목코드": str}).copy(); t["산 해"] = t.매수일.str[:4].astype(int); t["판 까닭"] = t["판 까닭"].fillna("보유 중"); t["바꿔 산 종목"] = t["바꿔 산 종목"].fillna(""); return t


def lists():
    """저장된 주문 목록. 새 목록이 앞에 온다."""
    L = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(ACCOUNT.glob("orders_*.json"), reverse=True)]
    return L or [json.loads((RESULTS / "dashboard_example.json").read_text(encoding="utf-8")) | dict(example=True)]


def market():
    """종목 이름과 시세가 있는 폴더. 주문 목록을 만들면 생기는 새 시세(cache/live)가 있으면 그것을, 없으면 연구용 시세를 쓴다."""
    return next((d for d in (CACHE / "live", CACHE) if (d / "ready.json").exists() or d == CACHE and (d / "meta.json").exists()), None)


@st.cache_data(show_spinner=False)
def names(folder, stamp):
    m = json.loads((folder / "meta.json").read_text(encoding="utf-8")); return dict(zip(m["tickers"], m["names"]))


@st.cache_data(show_spinner=False, max_entries=50)
def prices(folder, code, stamp):
    m = json.loads((folder / "meta.json").read_text(encoding="utf-8")); j = m["tickers"].index(code)
    d = pd.DataFrame({k: np.load(folder / f"m_{k}.npy", mmap_mode="r")[:, j] for k in ("aclose", "ma250", "sd250")}, pd.to_datetime(m["dates"])); return d[d.aclose.notna()]


def measure(E):
    """계좌마다의 누적 수익률, 연 수익률, 최대 하락, 샤프 지수. engine.stats와 같은 계산이다."""
    E = np.atleast_2d(E); r = E[:, 1:] / E[:, :-1] - 1; s = r.std(1, ddof=1); end = E[:, -1] / E[:, 0]
    return dict(누적=(end - 1) * 100, 연=(end ** (YEAR / E.shape[1]) - 1) * 100, 하락=(E / np.maximum.accumulate(E, 1) - 1).min(1) * 100, 샤프=np.divide(r.mean(1), s, out=np.zeros_like(s), where=s > 0) * YEAR ** .5)


def fall(E): return (E / np.maximum.accumulate(E, -1) - 1) * 100
def middle(E): return np.median(E, 0), np.quantile(E, .1, 0), np.quantile(E, .9, 0)


# ---------------------------------------------------------------- 그림
def draw(f, h=380, y="", alt="", unified=True, legend=True, key=None, **kw):
    """모든 그림에 같은 글꼴, 눈금, 범례를 입혀 보여 준다."""
    f.update_layout(height=h, margin=dict(l=8, r=8, t=34 if legend else 10, b=8), font=dict(family="Pretendard, 'Malgun Gothic', sans-serif", size=12, color=C["sub"]), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified" if unified else "closest",
                    hoverlabel=dict(bgcolor=C["bg"], bordercolor=C["soft"], font=dict(color=C["ink"], size=12)), showlegend=legend, legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(size=12, color=C["ink"])), bargap=.32, dragmode=False)
    f.update_xaxes(showgrid=False, linecolor=C["axis"], tickcolor=C["axis"], zeroline=False, fixedrange=True, automargin=True, tickformatstops=[dict(dtickrange=["M12", None], value="%Y"), dict(dtickrange=["M1", "M12"], value="%Y-%m"), dict(dtickrange=[None, "M1"], value="%m-%d")] if unified and isinstance(f.data[0], go.Scatter) else None); f.update_yaxes(tickformat=",", title=dict(text=y, font=dict(size=12)), gridcolor=C["grid"], zerolinecolor=C["axis"], zerolinewidth=1, fixedrange=True, automargin=True); f.update_layout(**kw)
    if unified and f.data and isinstance(f.data[0], go.Scatter): f.update_xaxes(hoverformat="%Y-%m-%d", showspikes=True, spikethickness=1, spikedash="solid", spikecolor=C["axis"], spikemode="across", nticks=9)
    st.plotly_chart(f, theme=None, config=PLOT, alt=alt or None, key=key)


def line(f, x, y, name, color, dash=None, w=2, hover="%{y:,.1f}%", **kw): f.add_scatter(x=x, y=y, name=name, mode="lines", line=dict(color=color, width=w, dash=dash), hovertemplate=hover, **kw)
def band(f, x, lo, hi, name="계좌 200개의 하위 10%~상위 10%"):
    f.add_scatter(x=x, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"); f.add_scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=C["band"], name=name, hoverinfo="skip")


def cards(items):
    """숫자 카드 한 줄. (이름, 값, 아래 글, 아래 글의 색, 도움말)"""
    for c, (a, v, d, color, tip) in zip(st.columns(len(items)), items): c.metric(a, v, d, color, help=tip, border=True, delta_arrow="off" if color in ("off", "gray") else "auto", height="stretch")


def title(text, note=None):
    st.subheader(text, anchor=False)
    if note: st.caption(note)


won = lambda v: f"{v:,.0f}원"
man = lambda v: f"{v / 1e4:,.0f}만원"
pt = lambda v, n=1: f"{v:+,.{n}f}%"
def tail(w, a, b):
    """받침에 맞는 조사를 붙인다. 한글로 끝나지 않으면 둘 다 적는다."""
    n = ord(w[-1]) - 0xAC00; return w + (f"{a}({b})" if not 0 <= n < 11172 else a if n % 28 else b)


SCORE = st.column_config.ProgressColumn("점수", min_value=0, max_value=100, format="%d점", width="small")


# ---------------------------------------------------------------- 주문 목록 만들기
def make(skip=()):
    """orders.py를 실행하고 진행 상황을 보여 준다."""
    env = os.environ | dict(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"); env.pop("KRX_CACHE_DIR", None)
    with st.status("주문 목록을 만드는 중입니다. 보통 1~2분 걸립니다.", expanded=True) as s:
        p = subprocess.Popen([sys.executable, str(HERE / "orders.py"), "--no-open", *(["--skip", *skip] if skip else [])], cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"); box, log = st.empty(), []
        for x in p.stdout: log.append(x.rstrip()); box.code("\n".join(log[-12:]), language=None)
        if p.wait(): s.update(label="주문 목록을 만들지 못했습니다.", state="error", expanded=True); box.error("\n\n".join([x for x in log if x][-3:])); return
    st.session_state.done = "새 주문 목록을 만들었습니다."; st.rerun()


# ---------------------------------------------------------------- 탭: 성과 요약
PRESETS = {"전체": None, "최근 1년": 1, "최근 3년": 3, "2020 코로나": ("2020-01-02", "2020-12-30"), "2022 하락장": ("2022-01-03", "2022-12-29")}


def pick(days):
    """기간 고르기. 단추, 날짜 두 칸, 막대가 서로 맞춰 움직인다."""
    lo, hi = days[0].date(), days[-1].date(); s = st.session_state; s.setdefault("range", (lo, hi)); s.setdefault("from", lo); s.setdefault("to", hi); s.setdefault("preset", "전체")

    def put(a, b, preset=None): s["range"], s["from"], s["to"], s["preset"] = (a, b), a, b, preset
    def by_preset():
        p = PRESETS.get(s.preset)
        if s.preset: put(*((lo, hi) if p is None else (max(lo, (days[-1] - pd.DateOffset(years=p)).date()), hi) if isinstance(p, int) else tuple(pd.Timestamp(x).date() for x in p)), s.preset)
    def by_date():
        if s["from"] and s["to"] and s["from"] < s["to"]: put(s["from"], s["to"])
        else: put(*s["range"])
    with st.container(border=True):
        a, b, c = st.columns([5, 1.6, 1.6], vertical_alignment="bottom"); a.segmented_control("기간", list(PRESETS), key="preset", on_change=by_preset); b.date_input("시작일", key="from", min_value=lo, max_value=hi, on_change=by_date, format="YYYY-MM-DD"); c.date_input("종료일", key="to", min_value=lo, max_value=hi, on_change=by_date, format="YYYY-MM-DD")
        st.slider("기간 범위", lo, hi, key="range", format="YYYY-MM-DD", label_visibility="collapsed", on_change=lambda: put(*s["range"]))
        i, j = days.searchsorted(pd.Timestamp(s["range"][0])), days.searchsorted(pd.Timestamp(s["range"][1]), "right"); i = min(i, len(days) - 20); j = max(j, i + 20)
        st.caption(f"`{days[i]:%Y-%m-%d} ~ {days[j - 1]:%Y-%m-%d}` {j - i:,}거래일({(j - i) / YEAR:.1f}년). 아래 카드와 그래프는 이 기간의 시작일을 0%로 맞춘 값입니다.")
    return i, j


@st.fragment
def summary():
    days, E, I = curves(stamp(CACHE / "dashboard.npz"))
    st.caption(":material/info: 수수료, 세금, 슬리피지를 뺀 백테스트 결과입니다. 매수 신호의 30%를 놓치고 규칙의 숫자도 조금씩 다른 계좌 200개로 셉니다. 과거 성과가 앞으로의 수익을 보장하지 않습니다.")
    i, j = pick(days); d, e = days[i:j], E[:, i:j]; e = e / e[:, [0]]; k = {n: v[i:j] / v[i] for n, v in I.items()}; m, q = measure(e), {n: {a: float(b[0]) for a, b in measure(v).items()} for n, v in k.items()}; avg = {a: float(b.mean()) for a, b in m.items()}; me, lo, hi = middle(e); mid = (me[-1] - 1) * 100
    cards([("누적 수익률", pt(mid), f"코스닥보다 {mid - q[KQ]['누적']:+,.1f}%p", "normal", "계좌 200개를 누적 수익률 순으로 세웠을 때 가운데 값"), ("연평균 수익률", pt(avg["연"]), f"코스닥보다 {avg['연'] - q[KQ]['연']:+.1f}%p", "normal", "계좌마다 구한 연 수익률의 평균"),
           ("샤프 지수", f"{avg['샤프']:.2f}", f"코스닥 {q[KQ]['샤프']:.2f}", "off", "수익률을 흔들림으로 나눈 값. 클수록 같은 흔들림으로 더 벌었다는 뜻"), ("최대 하락", pt(avg["하락"]), f"코스닥 {q[KQ]['하락']:+.1f}%", "off", "가장 높았던 때부터 가장 많이 빠진 폭. 계좌마다 구해 평균한 값"),
           ("코스닥을 이긴 계좌", f"{(m['누적'] > q[KQ]['누적']).mean() * 100:.0f}%", f"손실이 난 계좌 {(m['누적'] < 0).mean() * 100:.0f}%", "off", "계좌 200개 가운데 이 기간에 코스닥 지수보다 많이 번 계좌의 비율")])
    with st.container(border=True):
        a, b = st.columns([4, 1.5], vertical_alignment="center")
        with a: title("누적 수익률")
        log = b.toggle("로그 눈금 (시작 = 100)", key="log", help="같은 비율의 변화를 같은 높이로 보여 줍니다. 긴 기간에서 앞쪽의 변화가 잘 보입니다."); more = st.pills("더 볼 선", [KP], key="more", label_visibility="collapsed")
        g = (lambda v: v * 100) if log else (lambda v: (v - 1) * 100); h = "%{y:,.0f}" if log else "%{y:,.1f}%"; f = go.Figure(); band(f, d, g(lo), g(hi)); line(f, d, g(k[KQ]), KQ, C["index"], "dot", 1.8, h)
        if more: line(f, d, g(k[KP]), KP, C["other"], "dash", 1.8, h)
        line(f, d, g(me), f"{ME} (가운데 계좌)", C["me"], None, 2.4, h)
        draw(f, 420, "시작 = 100" if log else "누적 수익률(%)", f"누적 수익률. 전략 {mid:.0f}%, 코스닥 {q[KQ]['누적']:.0f}%", yaxis_type="log" if log else "linear", yaxis_dtick="D2" if log and hi.max() / lo.min() < 60 else None)
        st.caption(f"이 기간에 전략 **{pt(mid)}**, 코스닥 **{pt(q[KQ]['누적'])}**, 코스피 **{pt(q[KP]['누적'])}**. 음영은 계좌마다 결과가 얼마나 달랐는지를 보여 줍니다. 실제 계좌는 이 안의 어느 한 줄이 됩니다.")
    with st.container(border=True):
        title("고점에서 빠진 폭"); x, a, b = middle(fall(e)); z = fall(k[KQ]); f = go.Figure(); line(f, d, z, KQ, C["index"], "dot", 1.6); f.add_scatter(x=d, y=x, name=f"{ME} (가운데 계좌)", mode="lines", line=dict(color=C["down"], width=2), fill="tozeroy", fillcolor="rgba(248,113,113,.18)" if DARK else "rgba(185,28,28,.12)", hovertemplate="%{y:,.1f}%")
        draw(f, 280, "고점 대비(%)", "고점에서 빠진 폭"); st.caption(f"0%에 가까울수록 손실이 작습니다. 그날그날의 가운데 계좌를 이은 선이라, 계좌마다 가장 많이 빠진 폭의 평균({avg['하락']:.1f}%)보다 얕게 보입니다.")
    years(days, E, I); anyday(days, E, I); start(days, E, I)


def years(days, E, I):
    a, b = st.columns([1, 1.25]); y = lambda V, r: (lambda x: (x / x.shift(1).fillna(1.) - 1) * 100)(pd.DataFrame(np.atleast_2d(V / np.atleast_2d(V)[:, [0]]).T, days).resample(r).last())
    with a.container(border=True, height="stretch"):
        s, k = y(E, "YE").mean(axis=1), y(I[KQ], "YE")[0]; title("해마다의 수익률", f"{len(s)}년 가운데 {(s > k).sum()}년은 코스닥보다 많이 벌었고, " + (f"{(s < 0).sum()}년은 손실이었습니다." if (s < 0).any() else "손실인 해는 없었습니다.") + " 계좌 200개의 평균입니다."); f = go.Figure()
        for v, n, c in ((s, ME, C["me"]), (k, KQ, C["soft"])): f.add_bar(x=v.index.year, y=v, name=n, marker=dict(color=c, cornerradius=3), hovertemplate="%{y:+.1f}%")
        draw(f, 400, "%", "해마다의 수익률", bargroupgap=.08); f = None
    with b.container(border=True, height="stretch"):
        m = y(E, "ME").mean(axis=1); title("달마다의 수익률", f"{len(m)}개월 가운데 {(m > 0).mean() * 100:.0f}%가 이익이었습니다. 가장 좋았던 달 {m.max():+.1f}%, 가장 나빴던 달 {m.min():+.1f}%."); p = m.groupby([m.index.year, m.index.month]).first().unstack(); t = p.map(lambda v: "" if np.isnan(v) else f"{round(v) + 0:d}")
        f = go.Figure(go.Heatmap(z=p, x=[f"{c}월" for c in p.columns], y=[str(i) for i in p.index], text=t, texttemplate="%{text}", textfont=dict(size=11), colorscale=[[0, "#B4443F" if DARK else "#E58A86"], [.5, "#1A2438" if DARK else "#F6F8FB"], [1, "#2F67C7" if DARK else "#8FB0F0"]], zmid=0, zmin=-15, zmax=15, xgap=2, ygap=2, showscale=False, hovertemplate="%{y}년 %{x}: %{z:+.1f}%<extra></extra>"))
        draw(f, 400, "", "달마다의 수익률", unified=False, legend=False, yaxis=dict(autorange="reversed", showgrid=False, type="category"), xaxis=dict(side="top", type="category")); st.caption("숫자는 %입니다. 파란 칸은 이익, 붉은 칸은 손실인 달입니다.")


def anyday(days, E, I):
    with st.container(border=True):
        title("아무 날에나 시작했다면"); n = {"1년": 1, "3년": 3, "5년": 5}[st.segmented_control("보유 기간", ["1년", "3년", "5년"], default="3년", required=True, key="hold")] * YEAR
        R, k = E[:, n:] / E[:, :-n], I[KQ][n:] / I[KQ][:-n]; d = days[:-n]; r = np.median(R, 0); x = (r - k) * 100; w = int(r.argmin()); a, b = st.columns([1, 2.4])
        with a:
            st.markdown(f"아무 날에나 시작해 {n // YEAR}년을 두었다면 **{(R > k).mean() * 100:.0f}% 확률로** 코스닥보다 많이 벌었습니다.")
            st.metric("코스닥을 이긴 경우", f"{(R > k).mean() * 100:.0f}%", f"차이의 가운데 값 {np.median(R - k) * 100:+,.0f}%p", "off", border=True, delta_arrow="off"); st.metric("손실로 끝난 경우", f"{(R < 1).mean() * 100:.0f}%", f"수익률의 가운데 값 {np.median(R - 1) * 100:+,.0f}%", "off", border=True, delta_arrow="off"); st.metric("가장 나빴던 시작일", f"{d[w]:%Y-%m-%d}", f"{n // YEAR}년 뒤 {(r[w] - 1) * 100:+.1f}%, 코스닥 {(k[w] - 1) * 100:+.1f}%", "off", border=True, delta_arrow="off")
        with b:
            f = go.Figure(); f.add_scatter(x=d, y=np.maximum(x, 0), name="코스닥을 이긴 시작일", mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(52,211,153,.55)" if DARK else "rgba(4,120,87,.42)", hoverinfo="skip"); f.add_scatter(x=d, y=np.minimum(x, 0), name="코스닥에 진 시작일", mode="lines", line=dict(width=0), fill="tozeroy", fillcolor="rgba(248,113,113,.6)" if DARK else "rgba(185,28,28,.45)", hoverinfo="skip")
            line(f, d, x, "차이", C["index"], None, 1, "%{y:+,.1f}%p", showlegend=False); draw(f, 400, f"{n // YEAR}년 뒤 코스닥과의 차이(%p)", "시작일마다 코스닥과의 차이")
        st.caption("가로축은 시작한 날입니다. 겹치는 기간을 여러 번 세므로 보유 기간이 길수록 서로 다른 시장을 겪은 횟수는 적습니다. 위에서 고른 기간과 상관없이 전체 기간을 씁니다.")


def start(days, E, I):
    with st.container(border=True):
        title("그때 시작했다면 지금 얼마일까", "고른 달의 첫 거래일에 돈을 넣고 규칙대로 운용했을 때를 셉니다. 같은 돈을 코스닥 지수에 넣었을 때와 견줍니다."); P = days.to_period("M"); M = P.unique()[:-1]; a, b = st.columns([4, 1.3])
        s = a.select_slider("시작한 달", [f"{p}" for p in M], "2022-01", key="month"); w = b.number_input("넣은 돈(만원)", 100, 100000, 3000, 100, key="money"); i = int(np.argmax(P == pd.Period(s))); e = w * E[:, i:] / E[:, [i]]; k = w * I[KQ][i:] / I[KQ][i]; d = days[i:]; me, lo, hi = middle(e); x = measure(e)["하락"].mean()
        cards([(f"지금 평가금액 ({d[-1]:%Y-%m-%d})", f"{me[-1]:,.0f}만원", pt((me[-1] / w - 1) * 100), "normal", "계좌 200개 가운데 가운데 계좌"), ("계좌마다의 폭", f"{lo[-1]:,.0f}~{hi[-1]:,.0f}", "하위 10% ~ 상위 10%, 만원", "off", None), ("코스닥에 넣었다면", f"{k[-1]:,.0f}만원", pt((k[-1] / w - 1) * 100), "normal", None), ("도중에 가장 많이 빠진 폭", f"{x:.1f}%", f"그때 손실 약 {me.max() * -x / 100:,.0f}만원까지", "off", "계좌마다 구한 최대 하락의 평균. 금액은 가운데 계좌의 최고 금액에 이 비율을 곱한 어림값")])
        f = go.Figure(); band(f, d, lo, hi); line(f, d, k, KQ, C["index"], "dot", 1.8, "%{y:,.0f}만원"); line(f, d, me, f"{ME} (가운데 계좌)", C["me"], None, 2.4, "%{y:,.0f}만원"); f.add_hline(w, line=dict(color=C["axis"], width=1)); draw(f, 340, "만원", "시작한 달부터의 평가금액")


# ---------------------------------------------------------------- 탭: 오늘의 주문
def reason(x, V): return f"점수가 {V['rule']['dry']}거래일 내내 없음. {x['why']}" if x["none"] >= V["rule"]["dry"] else f"5일 평균 {x['score']}점" + (", 250일선 아래" if x["below"] else "")


def order(n, x, V):
    """주문 카드 한 장. 왼쪽이 팔 종목, 오른쪽이 살 종목이다."""
    what, b, o = x["what"], x["buy"], x["sell"]; sell, buy = what in ("교체", "팔기만", "팔기"), what in ("사기", "교체")
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"##### {n}. {what}", width="content")
            if x["part"]: st.badge("현금이 모자라 남은 만큼만", color="orange")
        if not (sell or buy):
            who = f"{b['name']}({b['code']})" if b else f"{o['name']}({o['code']})"; st.markdown(f"**{who}**: " + ("팔 수 없다고 적은 종목입니다. 팔 수 있는 날에 다시 팝니다." if b is None else {"현금 부족": "살 현금이 모자랍니다.", "1주 값이 더 비쌈": "넣을 금액이 1주 값보다 적습니다."}.get(what, "사거나 팔 수 없다고 적은 종목이 있거나, 팔지 못한 종목이 있어 자리가 없습니다.") + (f" {o['name']}도 팔지 않습니다." if o else ""))); return
        l, r = st.columns(2)
        with l:
            if sell: st.badge("팔기", icon=":material/remove:", color="blue"); st.markdown(f"**{o['name']}** `{o['code']}`"); st.metric("팔 주수", f"{o['shares']:,}주 모두", f"약 {won(o['value'])}", "off", delta_arrow="off"); st.caption(f"종가 {won(o['price'])}. {reason(o, V)}")
            else: st.badge("팔 종목 없음", color="gray"); st.caption("빈자리를 채우는 매수입니다. 가진 현금으로 삽니다.")
        with r:
            if buy:
                st.badge("사기", icon=":material/add:", color="red"); st.markdown(f"**{b['name']}** `{b['code']}`"); u, v = st.columns(2); p = v.number_input("예상 체결가(원)", 1, value=b["price"], step=1, key=f"px{V['day']}{b['code']}", help="마감 동시호가의 예상 체결가를 넣으면 살 주수를 다시 셉니다. 처음 값은 전날 종가입니다."); u.metric("살 주수", f"{int(x['money'] // (p * 1.00015)):,}주", f"{won(x['money'])}어치", "off", delta_arrow="off"); st.caption(f"신호 점수 {b['score']}점")
            else: st.badge("살 종목 없음", color="gray"); st.caption(f"현금이 모자라 {tail(b["name"], "은", "는")} 사지 않습니다. 빈자리는 다음 신호로 채웁니다." if b else "살 종목이 없어도 팝니다.")
        if what in ("교체", "팔기만"): st.caption(f":material/pan_tool: {tail(b["name"], "이", "가")} 상한가이거나 거래정지이면, 또는 {tail(o["name"], "이", "가")} 하한가이거나 거래정지이면 둘 다 멈춥니다.")
        elif what == "사기": st.caption(f":material/pan_tool: {tail(b["name"], "이", "가")} 상한가이거나 거래정지이면 멈춥니다.")
        else: st.caption(f":material/pan_tool: {tail(o["name"], "이", "가")} 하한가이거나 거래정지이면 멈춥니다.")


@st.fragment
def orders_tab(L):
    a, b = st.columns([3, 1.2], vertical_alignment="bottom"); n = b.selectbox("목록", range(len(L)), format_func=lambda n: L[n]["day"] + (" (예시)" if L[n].get("example") else ""), key="list"); V = L[n]; T = V["todo"]; act = [x for x in T if x["what"] in ("사기", "교체", "팔기만", "팔기")]
    with a: title(f"{V['day']} 다음 거래일의 종가 주문", f"`{V['day']}` 종가까지의 시세로 계산했습니다. 마감 동시호가(15:20~15:30)에 주문합니다.")
    if V.get("example"): st.info("아직 만든 주문 목록이 없어 예시를 보여 줍니다. 3,000만원짜리 가상 계좌가 이날 받았을 목록입니다.", icon=":material/science:")
    for w in V.get("warn", []): st.warning(w, icon=":material/warning:")
    if len(V["held"]) > V["rule"]["slots"]: st.warning(f"보유 종목이 {V['rule']['slots']}개보다 많습니다. 이 전략으로 산 종목만 적었는지 확인하세요.", icon=":material/warning:")
    cards([("오늘 할 일", f"{len(act)}건" if act else "없음", f"팔기 {sum(x['what'] in ('교체', '팔기만', '팔기') for x in T)}, 사기 {sum(x['what'] in ('사기', '교체') for x in T)}", "off", None), ("내 계좌", won(V["total"]), f"주식 {won(V['stock'])}", "off", None), ("가진 현금", won(V["cash"]), f"모두 체결되면 약 {won(V['after'])}", "off", "판 돈은 그날 쓰지 못하므로 매수는 가진 현금으로만 합니다"), ("한 종목에 넣을 금액", won(V["amount"]), "계좌의 10%", "off", None)])
    if not T:
        s, w = [x for x in V["signals"]], V["weak"]
        st.success("오늘은 할 일이 없습니다. " + ("새 매수 신호가 없습니다." if not s else f"새 매수 신호의 점수가 모두 {V['rule']['low']}점보다 낮습니다." if s[0]["low"] else "거래할 수 있는 보유 종목이 없습니다." if w is None else f"가장 좋은 신호 {s[0]['name']} {s[0]['score']}점, 가장 약한 보유 종목 {w['name']} {w['score']}점. " + ("250일선 아래라 신호의 점수가 더 높기만 하면 바꿉니다." if w["below"] else f"{V['rule']['swap']}점 넘게 차이가 나야 바꿉니다.")), icon=":material/check_circle:")
    for q, x in enumerate(T, 1): order(q, x, V)
    if act and not V.get("example") and n == 0:
        with st.container(border=True):
            title("멈춘 종목이 있으면", "상한가, 하한가, 거래정지 등으로 사거나 팔 수 없게 된 종목을 고르고 다시 계산합니다."); who = {x[s]["code"]: x[s]["name"] for x in T for s in ("buy", "sell") if x[s]}; a, b = st.columns([4, 1.2], vertical_alignment="bottom"); skip = a.multiselect("사거나 팔 수 없는 종목", list(who | {c: c for c in V["skip"]}), V["skip"], format_func=lambda c: f"{who.get(c, '')}({c})", placeholder="종목 고르기")
            if b.button("빼고 다시 계산", icon=":material/refresh:", width="stretch", disabled=set(skip) == set(V["skip"])): make(skip)
    state = {x["buy"]["code"]: x["what"] for x in T if x["buy"]}; out = {x["sell"]["code"] for x in act if x["sell"]}; a, b = st.columns(2)
    with a.container(border=True, height="stretch"):
        title(f"보유 종목 {len(V['held'])}개", "5일 평균 점수가 낮은 순입니다. 위에 있을수록 먼저 바뀝니다.")
        h = pd.DataFrame([{"종목": x["name"], "점수": x["score"], "평가금액": x["value"], "비중": x["value"] / V["total"] * 100, "상태": "오늘 팔기" if x["code"] in out else f"점수 없음 {x['none']}일째" if x["none"] else "250일선 아래" if x["below"] else "보유"} for x in V["held"]], columns=["종목", "점수", "평가금액", "비중", "상태"])
        st.dataframe(h, hide_index=True, height="content", column_config=dict(점수=SCORE, 평가금액=st.column_config.NumberColumn(format="%,d원"), 비중=st.column_config.NumberColumn(format="%.1f%%", width="small")))
    with b.container(border=True, height="stretch"):
        title(f"매수 신호 {len(V['signals'])}개", f"점수가 높은 순입니다. {V['rule']['low']}점보다 낮으면 사지 않습니다.")
        s = pd.DataFrame([{"종목": x["name"], "점수": x["score"], "종가": x["price"], "판단": {"사기": "오늘 사기", "교체": "오늘 사기", "팔기만": "현금 부족"}.get(state.get(x["code"]), state.get(x["code"])) or (f"{V['rule']['low']}점 미만" if x["low"] else "점수 차이 부족")} for x in V["signals"]], columns=["종목", "점수", "종가", "판단"])
        st.dataframe(s, hide_index=True, height="content", column_config=dict(점수=SCORE, 종가=st.column_config.NumberColumn(format="%,d원")))
    with st.expander("글로 보기 (복사용)", icon=":material/description:"):
        from orders import words
        st.code(words(V), language=None)


# ---------------------------------------------------------------- 탭: 내 계좌
@st.fragment
def account_tab(L):
    from orders import holdings, save
    f, V = ACCOUNT / "holdings.csv", L[0]; real = f.exists(); cash, own, m = 0, {}, market(); N = names(m, stamp(m / "meta.json")) if m else {}
    if real:
        try: cash, own = holdings()
        except SystemExit as e: st.error(str(e), icon=":material/error:")
    a, b = st.columns([1, 1.15])
    with a.container(border=True, height="stretch"):
        title("현금과 보유 종목 적기", "이 전략에 쓰는 돈과 이 전략으로 산 종목만 적습니다. 사고판 뒤에는 실제 체결된 주수와 남은 현금으로 고칩니다.")
        if not real: st.info("아직 내 계좌를 적지 않았습니다. 아래에 적고 저장하면 주문 목록을 만들 수 있습니다.", icon=":material/edit:")
        say = lambda c: f"{N.get(c, '이름 모름')} ({c})"; money = st.number_input("현금(원)", 0, value=cash, step=10000, key=f"cash{stamp(f)}", format="%d")
        e = st.data_editor(pd.DataFrame({"종목": [say(c) for c in own], "주수": list(own.values())}).astype({"종목": object, "주수": "Int64"}), num_rows="dynamic", hide_index=True, key=f"own{stamp(f)}", column_config=dict(종목=st.column_config.SelectboxColumn("종목 (이름이나 코드로 찾기)", options=[say(c) for c in {**N, **own}], required=True, width="medium"), 주수=st.column_config.NumberColumn(min_value=1, step=1, required=True, format="%,d주")))
        e = e.dropna(); new = {s[-7:-1]: int(q) for s, q in zip(e.종목, e.주수)}; twice = e.종목[e.종목.duplicated()].unique()
        if len(twice): st.error(f"두 번 적은 종목이 있습니다: {', '.join(twice)}", icon=":material/error:")
        if st.button("저장", type="primary", icon=":material/save:", disabled=bool(len(twice)) or (real and money == cash and new == own) or not (money or new)): save(int(money), new); st.session_state.done = "내 계좌를 저장했습니다. 고치기 전 내용은 account/holdings_이전.csv에 있습니다." if real else "내 계좌를 저장했습니다."; st.rerun()
        st.caption("이 컴퓨터의 `account/holdings.csv`에만 저장됩니다. 깃허브에는 올라가지 않습니다.")
    with b.container(border=True, height="stretch"):
        title("종목마다의 비중" + (" (예시)" if V.get("example") else ""), f"`{V['day']}` 종가 기준입니다. 살 때 10%씩 사고, 그 뒤에는 다시 맞추지 않습니다."); h = sorted(V["held"], key=lambda x: x["value"]); w = [V["cash"] / V["total"] * 100] + [x["value"] / V["total"] * 100 for x in h]; big = max(w[1:], default=0)
        f = go.Figure(go.Bar(x=w, y=["현금"] + [x["name"] for x in h], orientation="h", marker=dict(color=[C["soft"]] + [C["me"]] * len(h), cornerradius=3), text=[f"{v:.1f}%" for v in w], textposition="outside", textfont=dict(color=C["ink"]), cliponaxis=False, hovertemplate="%{y}: %{x:.1f}%<extra></extra>")); f.add_vline(10, line=dict(color=C["axis"], width=1, dash="dot"), layer="below"); f.update_traces(width=.6); draw(f, 60 + 36 * len(w), "", "종목마다의 비중", unified=False, legend=False, xaxis=dict(ticksuffix="%", range=[0, max(w) * 1.15]), yaxis=dict(showgrid=False, tickfont=dict(size=12, color=C["ink"])))
        st.caption(f"종목 {len(h)}개, 가장 큰 종목 {big:.1f}%. 점선은 살 때의 비중(10%)입니다.")


# ---------------------------------------------------------------- 탭: 종목 차트
@st.fragment
def chart_tab(L):
    m = market()
    if m is None: st.info("시세 파일이 없어 종목 차트를 보여 줄 수 없습니다."); return
    s = stamp(m / "meta.json"); N, T, V = names(m, s), trades(), L[0]; first = [x["code"] for x in V["held"]] + [x["code"] for x in V["signals"]]; codes = [c for c in dict.fromkeys(first + T.sort_values("매수일", ascending=False).종목코드.tolist() + list(N)) if c in N]
    with st.container(border=True):
        a, b = st.columns([3, 1.4], vertical_alignment="bottom"); c = a.selectbox("종목", codes, format_func=lambda c: f"{N[c]} ({c})", key="code", help="보유 종목, 매수 신호, 거래한 적이 있는 종목이 먼저 나옵니다. 이름이나 코드로 찾을 수 있습니다."); w = b.segmented_control("기간", ["1년", "3년", "전체"], default="3년", required=True, key="span"); d = prices(m, c, s)
        if d.empty: st.info("이 종목은 시세가 없습니다."); return
        d = d if w == "전체" else d[d.index >= d.index[-1] - pd.DateOffset(years=int(w[0]))]; top = d.ma250 + 1.65 * d.sd250; t = T[T.종목코드 == c]; p, g = d.aclose, d.aclose.iloc[-1] / d.ma250.iloc[-1] - 1
        cards([("종가", won(p.iloc[-1]), f"{d.index[-1]:%Y-%m-%d}", "off", "액면분할 등을 반영해 고친 값"), ("250일선과의 거리", "없음" if np.isnan(g) else pt(g * 100), "위에 있음" if g > 0 else "아래에 있음" if g <= 0 else "상장한 지 250일이 안 됨", "off", None), ("이 종목의 거래", f"{len(t)}번", f"승률 {(t['수익률%'] > 0).mean() * 100:.0f}%, 평균 {t['수익률%'].mean():+.1f}%" if len(t) else "백테스트에서 산 적 없음", "off", None)])
        f = go.Figure(); line(f, d.index, top, "매수 신호선 (250일선 + 1.65σ)", C["other"], "dot", 1.5, "%{y:,.0f}원"); line(f, d.index, d.ma250, "250일선", C["mid"], None, 1.6, "%{y:,.0f}원"); line(f, d.index, p, "종가", C["me"], None, 2, "%{y:,.0f}원")
        for k, n, sym, col in (("매수일", "산 날", "triangle-up", C["buy"]), ("매도일", "판 날", "triangle-down", C["sell"])):
            z = pd.to_datetime(t[k], errors="coerce").dropna(); z = z[z.isin(d.index)]
            if len(z): f.add_scatter(x=z, y=p[z], name=n, mode="markers", marker=dict(symbol=sym, size=13, color=col, line=dict(color=C["bg"], width=2)), hovertemplate=n)
        draw(f, 460, "원", f"{N[c]} 주가와 250일선"); st.caption("종가가 신호선을 아래에서 위로 넘은 날이 매수 신호입니다. 세모는 신호를 모두 본 백테스트 계좌가 실제로 사고판 날이고, 모두 다음 날 종가에 거래했습니다. **신호선 아래로 내려가도 팔지 않습니다.** 250일선 아래로 내려가면, 더 점수가 높은 새 신호가 나왔을 때 바꿉니다. '보유 중'은 백테스트의 마지막 날(2026-12-07) 기준입니다.")
    if len(t): st.dataframe(t.sort_values("매수일", ascending=False)[SHOW[2:]], hide_index=True, height="content", column_config=COLS)


# ---------------------------------------------------------------- 탭: 거래 기록
SHOW = ["종목명", "종목코드", "매수일", "매도일", "보유거래일", "매수가", "수익률%", "살 때 점수", "팔 때 점수", "판 까닭", "바꿔 산 종목"]
COLS = dict(보유거래일=st.column_config.NumberColumn("보유일", format="%d일", width="small"), 매수가=st.column_config.NumberColumn(format="%,d원"), **{"수익률%": st.column_config.NumberColumn("수익률", format="%+.1f%%"), "살 때 점수": st.column_config.NumberColumn(format="%.0f점", width="small"), "팔 때 점수": st.column_config.NumberColumn(format="%.0f점", width="small")})


@st.fragment
def trades_tab():
    T = trades(); lo, hi = int(T["산 해"].min()), int(T["산 해"].max()); st.caption(":material/info: 매수 신호를 하나도 놓치지 않은 백테스트 계좌 하나의 거래입니다. 규칙이 어떤 종목을 언제 사고팔았는지 보는 용도이고, 이 계좌의 총수익은 기대치로 쓰지 않습니다.")
    with st.container(border=True):
        a, b, c, d = st.columns([2, 1.6, 2, 1.6]); y = a.slider("산 해", lo, hi, (lo, hi), key="ty"); r = b.segmented_control("결과", ["이익", "손실"], key="tr"); w = c.multiselect("판 까닭", T["판 까닭"].unique().tolist(), key="tw", placeholder="모두"); q = d.text_input("종목 찾기", key="tq", placeholder="이름이나 코드")
    t = T[T["산 해"].between(*y)]; t = t[t["수익률%"] > 0] if r == "이익" else t[t["수익률%"] <= 0] if r == "손실" else t; t = t[t["판 까닭"].isin(w)] if w else t; t = t[t.종목명.str.contains(q.strip(), case=False, regex=False) | t.종목코드.str.contains(q.strip().upper(), regex=False)] if q.strip() else t
    if t.empty: st.info("조건에 맞는 거래가 없습니다."); return
    v = t["수익률%"]; g, l = v[v > 0], v[v <= 0]; one = lambda i: f"{t.종목명[i]} {t.매수일[i][:7]}"
    cards([("거래", f"{len(t):,}번", f"한 해 평균 {len(t) / max(1, y[1] - y[0] + 1):.0f}번", "off", None), ("승률", f"{(v > 0).mean() * 100:.0f}%", f"이익 {len(g)}, 손실 {len(l)}", "off", None), ("거래마다 평균", pt(v.mean()), f"가운데 값 {v.median():+.1f}%", "off", "비용을 뺀 값"), ("평균 이익 / 손실", f"{g.mean() if len(g) else 0:+.0f} / {l.mean() if len(l) else 0:+.0f}%", f"보유 평균 {t.보유거래일.mean():.0f}거래일", "off", "열에 다섯은 손실이지만 이익이 날 때 더 크게 벌어 전체로는 이익입니다"), ("가장 큰 이익", pt(v.max(), 0), one(v.idxmax()), "off", None), ("가장 큰 손실", pt(v.min(), 0), one(v.idxmin()), "off", None)])
    a, b = st.columns(2)
    with a.container(border=True, height="stretch"):
        title("수익률마다의 거래 수", "오른쪽 끝의 몇 안 되는 큰 이익이 성과의 많은 몫을 만듭니다. 100%를 넘으면 마지막 칸에 모았습니다."); e = np.arange(-60, 111, 10.); n = np.histogram(v.clip(-59.9, 109.9), e)[0]; x = (e[:-1] + e[1:]) / 2; tip = [f"{p:.0f}~{q:.0f}%" for p, q in zip(e[:-1], e[1:])]; tip[-1] = "100% 넘음"
        f = go.Figure(go.Bar(x=x, y=n, width=9, marker=dict(color=[C["me"] if k >= 0 else C["down"] for k in e[:-1]], cornerradius=3), customdata=tip, hovertemplate="%{customdata}: %{y}번<extra></extra>")); draw(f, 300, "거래 수", "수익률마다의 거래 수", unified=False, legend=False, xaxis=dict(ticksuffix="%", tickvals=[-50, -25, 0, 25, 50, 75, 100]))
    with b.container(border=True, height="stretch"):
        k = t.groupby("산 해")["수익률%"].agg(승률=lambda s: (s > 0).mean() * 100, 평균="mean", 거래="size"); title("해마다의 승률", "그해에 산 거래 가운데 이익으로 끝난 비율입니다. 점선은 50%입니다."); f = go.Figure(go.Bar(x=k.index, y=k.승률, marker=dict(color=C["me"], cornerradius=3), text=k.승률.round().astype(int), textposition="inside", insidetextanchor="end", textangle=0, textfont=dict(color=C["on"], size=11), customdata=k[["평균", "거래"]], hovertemplate="%{x}년: 승률 %{y:.0f}%, 평균 %{customdata[0]:+.1f}%, %{customdata[1]}번<extra></extra>")); f.add_hline(50, line=dict(color=C["axis"], width=1, dash="dot")); draw(f, 300, "승률(%)", "해마다의 승률", unified=False, legend=False, xaxis=dict(dtick=1 if len(k) < 9 else 2), yaxis=dict(range=[0, max(75, k.승률.max() * 1.1)]))
    st.dataframe(t.sort_values(["매수일", "종목코드"], ascending=False)[SHOW], hide_index=True, height=520, column_config=COLS)


# ---------------------------------------------------------------- 탭: 성과 검증
SPAN = {"전체": ("2013-01-10", "2026-12-07"), "2013-18": ("2013-01-10", "2018-12-31"), "2019-26": ("2019-01-02", "2026-12-07"), "2022-26": ("2022-01-03", "2026-12-07")}
RENAME = {"2차": "예전 전략 (2차, 여러 규칙이 다름)", "점수 차이 0": "교체 점수 차이 0점", "점수 차이 0.1": "교체 점수 차이 10점", "점수 차이 0.3": "교체 점수 차이 30점", "점수 하루치": "보유 점수를 하루치로", "점수 3일 평균": "보유 점수를 3일 평균으로", "점수 10일 평균": "보유 점수를 10일 평균으로", "슬리피지 0.5%": "슬리피지가 0.5%라면", "시가 매도": "시가에 팔기", "250일선 아래도 똑같이 봄": "250일선 규칙 없음", "점수 없는 날 3일": "점수 없는 날 3일이면 팔기", "점수 없는 날 10일": "점수 없는 날 10일이면 팔기", "점수가 없어도 팔지 않음": "점수가 없어도 팔지 않기"}


@st.fragment
def check_tab():
    days, E, I = curves(stamp(CACHE / "dashboard.npz")); X = facts(stamp(CACHE / "dashboard.json")); f3 = RESULTS / "results_final3_shake.csv"; S = table(f3.name, stamp(f3)); S = S[S.설정 == "3차"].set_index("기간"); one = lambda v: {k: float(x[0]) for k, x in measure(v).items()}
    cost = next(x for x in X["cost"] if x["계좌"] == "3,000만원"); lucky = {(x["뺀종목"], x["기간"]): x for x in X["lucky"]}; q = S.loc["전체"]
    cards([("전체 기간 연 수익률", pt(q.연수익), f"계좌에 따라 {q.하위10:.0f}~{q.상위10:.0f}%", "off", "계좌 200개의 평균과 하위 10%~상위 10%"), ("2022년부터 연 수익률", pt(S.연수익["2022-26"]), f"계좌에 따라 {S.하위10['2022-26']:.0f}~{S.상위10['2022-26']:.0f}%", "off", None), ("최대 하락", pt(q.최대하락), "대부분 2020년 3월", "off", None), ("3,000만원 계좌의 비용", f"연 {-cost['연 수익률에서 뺄 것%p']:+.1f}%p", "위 수익률에서 뺄 값", "off", "계좌가 커지면 호가를 더 밀어 올려 비용이 백테스트의 가정(한쪽 0.2%)보다 커집니다"), ("큰 이익 3종목을 빼면", pt(lucky[3, "2022-26"]["연수익"]), "2022년부터 연 수익률", "off", "계좌마다 그 기간에 가장 크게 번 세 종목을 빼고 다시 운용한 결과")])
    a, b = st.columns([1.15, 1])
    with a.container(border=True, height="stretch"):
        title("기간마다의 성과", "기간마다 새 계좌로 시작한 결과입니다."); R = []
        for p, (u, v) in SPAN.items():
            i, j = days.searchsorted(u), days.searchsorted(v, "right"); k, w = one(I[KQ][i:j]), one(I[KP][i:j]); R.append({"기간": p, "연 수익률": S.연수익[p], "하위 10%": S.하위10[p], "상위 10%": S.상위10[p], "코스닥": k["연"], "코스피": w["연"], "최대 하락": S.최대하락[p], "코스닥 하락": k["하락"], "샤프": S.샤프[p]})
        R = pd.DataFrame(R); f = go.Figure()
        for k, n, c in (("연 수익률", ME, C["me"]), ("코스닥", KQ, C["soft"]), ("코스피", KP, C["other"])): f.add_bar(x=R.기간, y=R[k], name=n, marker=dict(color=c, cornerradius=3), text=[f"{v:.1f}" for v in R[k]], textposition="outside", textfont=dict(color=C["ink"], size=11), cliponaxis=False, hovertemplate="%{y:+.1f}%", error_y=dict(type="data", symmetric=False, array=R["상위 10%"] - R[k], arrayminus=R[k] - R["하위 10%"], color=C["axis"], thickness=1.2, width=4) if n == ME else None)
        f.data[0].text, f.data[0].textposition = [f"{v:.1f}" for v in R["연 수익률"]], "inside"; f.data[0].update(textfont=dict(color=C["on"], size=11), insidetextanchor="start", textangle=0); draw(f, 330, "연 수익률(%)", "기간마다의 연 수익률", bargroupgap=.06, xaxis_type="category")
        st.dataframe(R, hide_index=True, height="content", column_config={k: st.column_config.NumberColumn(format="%.2f" if k == "샤프" else "%.1f%%") for k in R.columns[1:]})
    with b.container(border=True, height="stretch"):
        y = measure(E)["연"]; k = one(I[KQ])["연"]; title("계좌 200개의 연 수익률", f"매수 신호의 30%를 무작위로 놓치고 규칙의 숫자도 조금씩 다르게 했습니다. 가장 나쁜 계좌가 연 {y.min():.1f}%, 가장 좋은 계좌가 {y.max():.1f}%입니다."); e = np.arange(np.floor(min(y.min(), k)) - 1, y.max() + 2, 1.); n = np.histogram(y, e)[0]
        f = go.Figure(go.Bar(x=(e[:-1] + e[1:]) / 2, y=n, width=.9, marker=dict(color=C["me"], cornerradius=3), hovertemplate="%{x:.1f}% 안팎: %{y}개<extra></extra>")); f.add_vline(k, line=dict(color=C["index"], width=2, dash="dot"), annotation=dict(text=f"코스닥 {k:.1f}%", font=dict(color=C["ink"], size=12))); f.add_vline(y.mean(), line=dict(color=C["ink"], width=1.5), annotation=dict(text=f"평균 {y.mean():.1f}%", font=dict(color=C["ink"], size=12))); draw(f, 440, "계좌 수", "계좌 200개의 연 수익률 분포", unified=False, legend=False, xaxis=dict(ticksuffix="%"), margin=dict(l=8, r=8, t=28, b=8))
    a, b = st.columns(2)
    with a.container(border=True, height="stretch"):
        title("크게 번 종목이 없었다면", "계좌들이 가장 크게 번 종목을 빼고 처음부터 다시 운용했습니다. 최근일수록 몇 종목에 기대는 몫이 큽니다."); f = go.Figure()
        for n, name, c in ((0, "그대로", C["me"]), (1, "1종목 뺌", "#6F9BEF" if not DARK else "#3A66AE"), (3, "3종목 뺌", "#B4CBF7" if not DARK else "#2A4778")): f.add_bar(x=list(SPAN)[1:], y=[lucky[n, p]["연수익"] for p in list(SPAN)[1:]], name=name, marker=dict(color=c, cornerradius=3), text=[f"{lucky[n, p]['연수익']:.1f}" for p in list(SPAN)[1:]], textposition="outside", textfont=dict(color=C["ink"], size=11), cliponaxis=False, hovertemplate="%{y:.1f}%")
        draw(f, 300, "연 수익률(%)", "크게 번 종목을 뺐을 때의 연 수익률", bargroupgap=.06, xaxis_type="category"); st.caption("뺀 종목: " + " / ".join(f"{p} {', '.join(lucky[3, p]['종목'])}" for p in list(SPAN)[1:]))
    with b.container(border=True, height="stretch"):
        title("계좌가 커지면 비용이 얼마나 늘까", "백테스트는 한 번 사거나 팔 때 0.2%가 든다고 보았습니다. 그보다 더 드는 만큼을 연 수익률에서 뺍니다."); o = pd.DataFrame(X["cost"]); v = -o["연 수익률에서 뺄 것%p"]; size = o.계좌.replace({"10,000만원": "1억원", "20,000만원": "2억원"})
        f = go.Figure(go.Bar(x=size, y=v, marker=dict(color=[C["me"] if k == "3,000만원" else C["soft"] for k in o.계좌], cornerradius=3), text=[f"{k:+.1f}" for k in v], textposition="outside", textfont=dict(color=C["ink"], size=12), cliponaxis=False, hovertemplate="%{x}: 연 %{y:+.1f}%p<extra></extra>")); draw(f, 300, "연 수익률의 변화(%p)", "계좌 크기마다의 비용", unified=False, legend=False, xaxis_type="category", yaxis_range=[min(v) * 1.18, max(max(v), 0) * 1.8 + .2]); st.caption(f"3,000만원이면 한 번에 약 {cost['한 번의 비용%']:.2f}%가 듭니다. 5,000만원을 넘기면 주문을 나누는 방법을 다시 살펴볼 만합니다. 호가 단위와 거래대금으로 어림한 값입니다.")
    with st.container(border=True):
        title("규칙을 바꾸면", "지금 규칙에서 하나만 바꿨을 때 연 수익률이 몇 %p 달라지는지입니다. 계좌 200개 평균에서 2%p 안쪽의 차이는 운으로도 생깁니다."); G = table("results_final3.csv", stamp(RESULTS / "results_final3.csv")); G = G[G.계좌수 > 1]; Y, M = G.pivot(index="설정", columns="기간", values="연수익"), G.pivot(index="설정", columns="기간", values="최대하락"); P = list(SPAN)[1:]; o = [n for n in G.설정.unique() if n != "3차"]
        d = (Y.loc[o, P] - Y.loc["3차", P]).assign(**{"최대 하락 (2019-26)": M.loc[o, "2019-26"] - M.loc["3차", "2019-26"]}).rename(index=lambda n: RENAME.get(n, n)); lim = lambda v: "" if abs(v) < 2 else f"color:{C['up'] if v > 0 else C['down']};font-weight:600"
        st.dataframe(d.rename_axis("바꾼 규칙").reset_index().style.map(lim, subset=P).format("{:+.1f}%p", subset=d.columns), hide_index=True, height=420); st.caption(f"견주는 기준은 숫자를 흔들지 않은 지금 규칙입니다(연 {Y.loc['3차', '2013-18']:.1f}%, {Y.loc['3차', '2019-26']:.1f}%, {Y.loc['3차', '2022-26']:.1f}%). 최대 하락은 +이면 덜 빠졌다는 뜻입니다. 2%p보다 큰 차이만 색을 넣었습니다.")


# ---------------------------------------------------------------- 옆 칸과 화면
def side(real):
    with st.sidebar:
        st.markdown("### :material/candlestick_chart: KOSDAQ Bollinger Breakout"); st.caption("코스닥 전용. 250일선 위로 크게 올라선 종목 가운데 모델 점수가 높은 9종목을 들고 갑니다."); st.badge("3차 확정 규칙", icon=":material/verified:", color="violet")
        ready = (ACCOUNT / "holdings.csv").exists(); go_ = st.button("오늘 주문 목록 만들기", type="primary", icon=":material/playlist_add_check:", width="stretch", disabled=not ready)
        if go_: make()
        st.caption("수집기로 전날 시세를 받은 뒤 누릅니다. 1~2분 걸립니다." if real else "내 계좌를 적었으니 누를 수 있습니다. 누르면 아껴 둔 2026-12-08 뒤의 시세를 처음 쓰게 됩니다." if ready else "'내 계좌' 탭에 현금과 보유 종목을 적으면 켜집니다. 실제로 운용을 시작할 때 쓰세요.")
        with st.expander("하루 순서", icon=":material/schedule:"): st.markdown("1. **14시쯤** 전날 시세가 올라오면 수집기의 `update_all.cmd`를 실행합니다.\n2. 위의 단추로 주문 목록을 만듭니다.\n3. **15:20~15:30** 팔 종목과 살 종목을 마감 동시호가로 주문합니다. 사거나 팔 수 없는 종목이 있으면 빼고 다시 계산합니다.\n4. 체결된 주수와 남은 현금을 '내 계좌' 탭에 고칩니다.")
        with st.expander("규칙 요약", icon=":material/rule:"): st.markdown("- **살 종목**: 종가가 250일선보다 1.65σ 위로 올라선 종목. 250일선보다 27% 넘게 위에 있거나 거래가 과열된 종목은 뺍니다.\n- **순서**: 모델 점수가 높은 것부터. 40점 미만은 사지 않습니다.\n- **자리**: 9종목, 살 때 계좌의 10%씩. 나머지 10%는 현금으로 둡니다.\n- **교체**: 새 신호가 가장 약한 보유 종목보다 20점 넘게 높을 때. 250일선 아래로 내려간 종목은 점수가 더 높기만 하면 바꿉니다.\n- **팔기**: 점수가 5거래일 내내 없으면 팝니다. 손절선이나 보유 기한은 없습니다.\n- **거래**: 신호 다음 날 종가.")
        with st.expander("말뜻", icon=":material/menu_book:"): st.markdown("- **점수**: 앞으로 5·10·20일 수익률을 예측한 모델의 순위. 100점이 가장 좋고 50점이 중간입니다.\n- **σ**: 250일 동안 주가가 흔들린 폭(표준편차).\n- **250일선**: 최근 250거래일 종가의 평균.\n- **가운데 계좌**: 계좌 200개를 순서대로 세웠을 때 한가운데.\n- **슬리피지**: 생각한 값과 실제 체결된 값의 차이.")
        with st.expander("명령으로 하기", icon=":material/terminal:"): st.code("python orders.py\npython orders.py --skip 012345\npython dashboard_data.py", language="bash"); st.caption("차례로 주문 목록 만들기, 종목을 빼고 다시 계산하기, 전략을 바꾼 뒤 성과 자료 다시 만들기입니다.")


def main():
    L = lists(); V = L[0]; real = not V.get("example"); side(real)
    if x := st.session_state.pop("done", None): st.toast(x, icon=":material/check_circle:")
    if not (CACHE / "dashboard.npz").exists(): st.warning("성과 자료가 없습니다. `python dashboard_data.py`를 한 번 실행하세요.", icon=":material/warning:"); st.stop()
    days = curves(stamp(CACHE / "dashboard.npz"))[0]; a, b = st.columns([3, 1.6], vertical_alignment="center")
    a.title("KOSDAQ Bollinger Breakout", anchor=False); a.caption(f"주문 목록 `{V['day']}`{'' if real else ' (예시)'} | 백테스트 `{days[0]:%Y-%m-%d} ~ {days[-1]:%Y-%m-%d}`")
    with b.container(horizontal=True, horizontal_alignment="right", gap="xsmall"):
        n = sum(x["what"] in ("사기", "교체", "팔기만", "팔기") for x in V["todo"]); st.badge("예시 계좌" if not real else f"할 일 {n}건" if n else "할 일 없음", icon=":material/science:" if not real else ":material/notifications:" if n else ":material/check:", color="orange" if not real else "red" if n else "green"); st.badge(f"보유 {len(V['held'])}/{V['rule']['slots']}종목", color="blue"); st.badge(f"현금 {V['cash'] / V['total'] * 100:.0f}%", color="gray")
    T = {":material/monitoring: 성과 요약": summary, ":material/receipt_long: 오늘의 주문": lambda: orders_tab(L), ":material/account_balance_wallet: 내 계좌": lambda: account_tab(L), ":material/show_chart: 종목 차트": lambda: chart_tab(L), ":material/history: 거래 기록": trades_tab, ":material/fact_check: 성과 검증": check_tab}
    for t, f in zip(st.tabs(list(T), default=list(T)[1 if real else 0], key="tab", on_change="rerun"), T.values()):
        if t.open:
            with t: f()


main()
