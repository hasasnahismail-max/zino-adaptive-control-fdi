import base64
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

FAV_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="16" fill="#2B303A"/><path d="M16 21 L24 11 L29 22 L36 10 L41 22 L49 13 L45 26 Z" fill="#7A5600"/><path d="M12 40 Q22 26 32 40 T52 35" fill="none" stroke="#E8F8F0" stroke-width="4" stroke-linecap="round"/></svg>'
FAV_URI = "data:image/svg+xml;base64," + base64.b64encode(FAV_SVG.encode()).decode()

BADGE_SVG = '<svg width="56" height="56" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg"><polygon points="32,2 59,17 59,47 32,62 5,47 5,17" fill="#E8F8F0" stroke="#7A5600" stroke-width="3"/><path d="M17 22 L25 11 L30 23 L36 10 L41 23 L48 13 L44 26 Z" fill="#2B303A"/><path d="M13 40 Q22 27 32 40 T51 35" fill="none" stroke="#A63A50" stroke-width="3.2" stroke-linecap="round"/><polygon points="45,42 52,48 45,54 38,48" fill="#7A5600"/></svg>'
TWIN_SVG = '<svg width="22" height="22" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg"><rect x="6" y="7" width="6" height="21" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.4"/><rect x="20" y="7" width="6" height="21" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.4"/><line x1="9" y1="2" x2="9" y2="7" stroke="#7A5600" stroke-width="1.6"/><line x1="23" y1="2" x2="23" y2="7" stroke="#7A5600" stroke-width="1.6"/><line x1="12" y1="17" x2="20" y2="17" stroke="#7A5600" stroke-width="2"/></svg>'
RED_SVG = '<svg width="22" height="22" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg"><rect x="5" y="13" width="6" height="15" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.3"/><polygon points="5,13 8,5 11,13" fill="#7A5600"/><rect x="13" y="11" width="6" height="17" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.3"/><path d="M13 11 Q16 4 19 11 Z" fill="#A63A50"/><rect x="21" y="14" width="6" height="14" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.3"/><polygon points="21,14 24,7 27,14" fill="#7A5600"/></svg>'
KAABA_SVG = '<svg width="22" height="22" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg"><rect x="6" y="7" width="20" height="20" rx="2" fill="#1F232B" stroke="#7A5600" stroke-width="1.6"/><line x1="6" y1="13" x2="26" y2="13" stroke="#7A5600" stroke-width="2.4"/><rect x="17" y="18" width="5" height="9" fill="none" stroke="#7A5600" stroke-width="1.4"/></svg>'

st.set_page_config(page_title="ZINO Neuro-Adaptive Control & FDI", page_icon=FAV_URI, layout="wide")

valid_langs = {"EN", "RU", "AR"}
qp_lang = str(st.query_params.get("lang", "")).upper()
if "zino_lang" not in st.session_state:
    st.session_state.zino_lang = qp_lang if qp_lang in valid_langs else "AR"
elif qp_lang in valid_langs and qp_lang != st.session_state.zino_lang:
    st.session_state.zino_lang = qp_lang

def set_language(code):
    if code in valid_langs:
        st.session_state.zino_lang = code
        st.query_params["lang"] = code

TXT = {
    "EN": {
        "dir": "ltr", "title": "ZINO Neuro-Adaptive Control & FDI Simulator",
        "sub": "Second-Order Plant • Discrete Kalman Filter • Fault Detection & Isolation • CSV Replay",
        "sb": "Control & Replay Panel", "mode": "Operating Mode", "m_csv": "CSV Data Replay", "m_sim": "Synthetic Simulation",
        "sp": "Target Setpoint", "thr": "Residual Threshold", "kp": "Base Kp", "ki": "Base Ki", "kd": "Base Kd",
        "sim_note": "Synthetic Simulation — Computed automatically from the active scenario parameters",
        "dur": "Duration (s)", "noise": "Sensor Noise (σ)", "flt": "Fault Scenario",
        "f1": "Actuator Loss (-65%)", "f2": "Load Shock (-25 N)", "f3": "Noise Burst + Loss", "f4": "No Fault",
        "ftime": "Fault Time (s)", "c1": "Fixed PID RMSE", "c2": "ZINO RMSE", "c3": "Kalman Suppression", "c4": "FDI Latency",
        "none": "None", "csv_note": "CSV Data Replay — Upload a sensor CSV log or download the sample dataset",
        "up": "Upload CSV", "fdt": "Fallback dt (s)", "dl": "Download Sample CSV",
        "mcol": "Measurement Column", "tcol": "Time Column", "auto": "Auto from dt",
        "s1": "Samples", "s2": "Raw RMSE", "s3": "Kalman RMSE", "s4": "Anomalies",
        "xt": "Time (s)", "y1s": "State", "y2s": "Severity (%) / Gain", "y1c": "Signal", "y2c": "Residual / Gain",
        "l_sp": "Setpoint", "l_ns": "Noisy Sensor", "l_fx": "Fixed PID", "l_zn": "ZINO Adaptive",
        "l_sv": "Severity (%)", "l_kp": "Kp(t)", "l_rw": "Raw CSV", "l_kf": "Kalman", "l_rs": "Residual", "l_th": "Threshold",
    },
    "RU": {
        "dir": "ltr", "title": "ZINO Neuro-Adaptive Control & FDI Simulator",
        "sub": "Модель 2-го порядка • Дискретный фильтр Калмана • FDI • CSV Replay",
        "sb": "Панель управления", "mode": "Режим работы", "m_csv": "Воспроизведение CSV", "m_sim": "Синтетическая симуляция",
        "sp": "Уставка", "thr": "Порог невязки", "kp": "Базовый Kp", "ki": "Базовый Ki", "kd": "Базовый Kd",
        "sim_note": "Синтетическая симуляция — расчёт по параметрам активного сценария",
        "dur": "Длительность (с)", "noise": "Шум датчика (σ)", "flt": "Сценарий отказа",
        "f1": "Потеря привода (-65%)", "f2": "Удар нагрузки (-25 Н)", "f3": "Шум + потеря привода", "f4": "Без отказа",
        "ftime": "Время отказа (с)", "c1": "RMSE PID", "c2": "RMSE ZINO", "c3": "Подавление шума", "c4": "Задержка FDI",
        "none": "Нет", "csv_note": "Воспроизведение CSV — загрузите CSV-файл или скачайте пример данных",
        "up": "Загрузить CSV", "fdt": "Шаг dt (с)", "dl": "Скачать пример CSV",
        "mcol": "Столбец измерений", "tcol": "Столбец времени", "auto": "Авто из dt",
        "s1": "Отсчётов", "s2": "RMSE исходного", "s3": "RMSE Калмана", "s4": "Аномалий",
        "xt": "Время (с)", "y1s": "Состояние", "y2s": "Тяжесть (%) / Коэфф.", "y1c": "Сигнал", "y2c": "Невязка / Коэфф.",
        "l_sp": "Уставка", "l_ns": "Шум датчика", "l_fx": "Фикс. PID", "l_zn": "Адаптивный ZINO",
        "l_sv": "Тяжесть (%)", "l_kp": "Kp(t)", "l_rw": "CSV", "l_kf": "Калман", "l_rs": "Невязка", "l_th": "Порог",
    },
    "AR": {
        "dir": "rtl", "title": "ZINO Neuro-Adaptive Control & FDI Simulator",
        "sub": "نموذج مرتبة ثانية • مرشح كالمان المنفصل • كشف وعزل الأعطال • إعادة تشغيل CSV",
        "sb": "لوحة التحكم", "mode": "وضع التشغيل", "m_csv": "إعادة تشغيل CSV", "m_sim": "محاكاة اصطناعية",
        "sp": "نقطة الضبط", "thr": "عتبة الباقي", "kp": "أساس Kp", "ki": "أساس Ki", "kd": "أساس Kd",
        "sim_note": "محاكاة اصطناعية — تُحسب تلقائياً وفق إعدادات السيناريو النشط",
        "dur": "المدة (ث)", "noise": "ضوضاء المستشعر (σ)", "flt": "سيناريو العطل",
        "f1": "فقدان المشغّل (-65%)", "f2": "صدمة حمل (-25 ن)", "f3": "ضوضاء + فقدان المشغّل", "f4": "بدون عطل",
        "ftime": "زمن العطل (ث)", "c1": "خطأ PID الثابت", "c2": "خطأ ZINO", "c3": "كبح الضوضاء", "c4": "زمن الاكتشاف",
        "none": "لا يوجد", "csv_note": "إعادة تشغيل CSV — ارفع ملف CSV لقراءات المستشعر أو حمّل العينة الجاهزة",
        "up": "رفع CSV", "fdt": "الخطوة dt (ث)", "dl": "تنزيل عينة CSV",
        "mcol": "عمود القياس", "tcol": "عمود الزمن", "auto": "تلقائي من dt",
        "s1": "العينات", "s2": "خطأ الخام", "s3": "خطأ كالمان", "s4": "الشذوذ",
        "xt": "الزمن (ث)", "y1s": "الحالة", "y2s": "الشدة (%) / الكسب", "y1c": "الإشارة", "y2c": "الباقي / الكسب",
        "l_sp": "نقطة الضبط", "l_ns": "مستشعر مشوّش", "l_fx": "PID ثابت", "l_zn": "ZINO التكيفي",
        "l_sv": "الشدة (%)", "l_kp": "Kp(t)", "l_rw": "CSV خام", "l_kf": "كالمان", "l_rs": "الباقي", "l_th": "العتبة",
    },
}

active_lang = st.session_state.zino_lang
T = TXT[active_lang]

st.markdown(f"""<style>
.stApp {{ background-color: #2B303A; color: #E8F8F0; direction: {T["dir"]}; }}
.stApp > header {{ background-color: #2B303A; }}
section[data-testid="stSidebar"] {{ background-color: #22262E; border-right: 2px solid #7A5600; direction: {T["dir"]}; }}
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] div {{ color: #E8F8F0; }}
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{ background-color: #E8F8F0 !important; color: #1F2421 !important; font-weight: 700 !important; }}
section[data-testid="stSidebar"] div[data-baseweb="select"] span {{ color: #1F2421 !important; }}
section[data-testid="stSidebar"] button {{ background-color: #E8F8F0 !important; color: #22262E !important; border: 2px solid #7A5600 !important; font-weight: 700 !important; }}
.z-card {{ background: linear-gradient(135deg, #383E4A 0%, #232730 100%); border: 2px solid #7A5600; border-radius: 14px; padding: 18px 22px; margin-bottom: 14px; }}
.z-row {{ display: flex; align-items: center; gap: 14px; }}
.z-title {{ font-size: 23px; font-weight: 800; color: #E8F8F0; margin: 0; }}
.z-sub {{ font-size: 13px; color: #E8F8F0; opacity: 0.9; margin: 6px 0 10px 0; }}
.z-sig {{ display: inline-block; background-color: #E8F8F0; color: #A63A50; font-weight: 800; font-size: 13px; padding: 5px 12px; border-radius: 7px; border-left: 5px solid #7A5600; }}
.z-lbox {{ background-color: #383E4A; border: 1.5px solid #7A5600; border-radius: 12px; padding: 10px 14px; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }}
.z-litem {{ display: inline-flex; align-items: center; gap: 8px; background-color: #2B303A; color: #E8F8F0; border: 1px solid #7A5600; border-radius: 8px; padding: 5px 10px; font-size: 12.5px; font-weight: 700; }}
.z-note {{ background-color: #E8F8F0; color: #7A5600; border-left: 6px solid #7A5600; border-radius: 10px; padding: 10px 14px; font-weight: 700; margin-bottom: 14px; }}
div[data-testid="stMetric"] {{ background-color: #E8F8F0; border: 2px solid #7A5600; border-radius: 12px; padding: 12px 14px; }}
div[data-testid="stMetric"] label, div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{ color: #22262E !important; }}
div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {{ color: #7A5600 !important; }}
</style>""", unsafe_allow_html=True)

st.markdown(f'<div class="z-card"><div class="z-row"><div>{BADGE_SVG}</div><div class="z-title">{T["title"]}</div></div><div class="z-sub">{T["sub"]}</div><div class="z-sig">Ismail Hasasna</div></div>', unsafe_allow_html=True)
st.markdown(f'<div class="z-lbox"><div style="display:flex;gap:8px;flex-wrap:wrap;"><span class="z-litem">{TWIN_SVG}<span>EN</span></span><span class="z-litem">{RED_SVG}<span>RU</span></span><span class="z-litem">{KAABA_SVG}<span>AR</span></span></div><div style="font-size:12.5px;font-weight:700;color:#E8F8F0;">{active_lang}</div></div>', unsafe_allow_html=True)

b1, b2, b3 = st.columns(3)
b1.button("EN", use_container_width=True, key="z_lang_en", type="primary" if active_lang == "EN" else "secondary", on_click=set_language, args=("EN",))
b2.button("RU", use_container_width=True, key="z_lang_ru", type="primary" if active_lang == "RU" else "secondary", on_click=set_language, args=("RU",))
b3.button("AR", use_container_width=True, key="z_lang_ar", type="primary" if active_lang == "AR" else "secondary", on_click=set_language, args=("AR",))
class KF1D:
    def __init__(self, dt, q_var, r_var, x0=0.0):
        self.dt = max(float(dt), 1e-4)
        self.x = np.array([[float(x0)], [0.0]], dtype=float)
        self.F = np.array([[1.0, self.dt], [0.0, 1.0]], dtype=float)
        self.H = np.array([[1.0, 0.0]], dtype=float)
        self.Q = max(float(q_var), 1e-7) * np.array([[0.25 * self.dt**4, 0.5 * self.dt**3], [0.5 * self.dt**3, self.dt**2]], dtype=float)
        self.R = np.array([[max(float(r_var), 1e-6)]], dtype=float)
        self.P = np.eye(2, dtype=float)

    def step(self, z):
        xp = self.F @ self.x
        Pp = self.F @ self.P @ self.F.T + self.Q
        inn = np.array([[float(z)]], dtype=float) - (self.H @ xp)
        s = max(float((self.H @ Pp @ self.H.T + self.R)[0, 0]), 1e-9)
        k = (Pp @ self.H.T) / s
        self.x = xp + k @ inn
        self.P = (np.eye(2, dtype=float) - k @ self.H) @ Pp
        return float(self.x[0, 0]), float(self.x[1, 0]), float(abs(inn[0, 0]) / np.sqrt(s))

class Plant2:
    def __init__(self, dt, m=1.2, c=0.8, k=0.5, g=1.0):
        self.dt, self.m, self.c, self.k, self.g = max(float(dt), 1e-4), max(float(m), 1e-3), float(c), float(k), float(g)
        self.y = self.dy = 0.0

    def step(self, u, dist=0.0):
        ddy = (self.g * float(np.clip(u, -50.0, 50.0)) + float(dist) - self.c * self.dy - self.k * self.y) / self.m
        self.dy += ddy * self.dt
        self.y += self.dy * self.dt
        return float(self.y)

class APID:
    def __init__(self, dt, kp, ki, kd, adapt=True):
        self.dt, self.adapt = max(float(dt), 1e-4), bool(adapt)
        self.kp0, self.ki0, self.kd0 = float(kp), float(ki), float(kd)
        self.kp, self.ki, self.kd = self.kp0, self.ki0, self.kd0
        self.integ = self.prev = 0.0
        self.fac = 1.0

    def out(self, sp, y, dy, sev=0.0):
        e = float(sp) - float(y)
        s = float(np.clip(sev, 0.0, 1.0))
        if self.adapt:
            self.fac += 0.08 * ((1.0 + 1.45 * s + 0.15 * np.tanh(abs(e) / 10.0)) - self.fac)
            self.kp = self.kp0 * self.fac
            self.ki = self.ki0 * (1.0 + 1.8 * s)
            self.kd = self.kd0 * np.sqrt(max(self.fac, 1e-4))
        else:
            self.kp, self.ki, self.kd = self.kp0, self.ki0, self.kd0
        self.integ = float(np.clip(self.integ + e * self.dt, -30.0, 30.0))
        d = -float(dy) if self.adapt else (e - self.prev) / self.dt
        self.prev = e
        return float(self.kp * e + self.ki * self.integ + self.kd * d)

def make_sample(dt=0.02, dur=20.0):
    n = max(int(dur / max(dt, 1e-4)), 20)
    t = np.linspace(0.0, float(dur), n)
    rng = np.random.default_rng(101)
    y = 55.0 * (1.0 - np.exp(-t / 1.8)) + rng.normal(0.0, 1.4, size=n)
    y = np.where(t >= 9.0, y - 14.0, y)
    i = int(13.5 / max(dt, 1e-4))
    if 0 <= i < n:
        y[i : min(n, i + 4)] += 22.0
    return pd.DataFrame({"time": np.round(t, 4), "measurement": np.round(y, 4)})

def draw_fig(fig, xl, y1, y2):
    fig.update_layout(
        height=600, template="plotly_dark", paper_bgcolor="#22262E", plot_bgcolor="#E8F8F0",
        font=dict(color="#E8F8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, bgcolor="#2B303A", bordercolor="#7A5600", borderwidth=1.5),
        margin=dict(t=100, r=20, b=50, l=60),
    )
    fig.update_xaxes(title_text=xl, gridcolor="rgba(43,48,58,0.18)", tickfont=dict(color="#22262E"), row=2, col=1)
    fig.update_yaxes(title_text=y1, gridcolor="rgba(43,48,58,0.18)", tickfont=dict(color="#22262E"), row=1, col=1)
    fig.update_yaxes(title_text=y2, gridcolor="rgba(122,86,0,0.22)", tickfont=dict(color="#7A5600"), row=2, col=1)
    return fig

st.sidebar.markdown(f"### {T['sb']}")
mode = st.sidebar.radio(T["mode"], [T["m_csv"], T["m_sim"]], key=f"mode_radio_{active_lang}")
sp = st.sidebar.slider(T["sp"], 10.0, 120.0, 60.0, 5.0, key="sl_sp")
thr = st.sidebar.slider(T["thr"], 1.2, 6.0, 2.4, 0.2, key="sl_thr")
kp_b = st.sidebar.number_input(T["kp"], 0.5, 10.0, 2.2, 0.1, key="ni_kp")
ki_b = st.sidebar.number_input(T["ki"], 0.1, 5.0, 0.9, 0.1, key="ni_ki")
kd_b = st.sidebar.number_input(T["kd"], 0.1, 5.0, 1.1, 0.1, key="ni_kd")
if mode == T["m_sim"]:
    st.markdown(f'<div class="z-note">{T["sim_note"]}</div>', unsafe_allow_html=True)
    dur = st.sidebar.slider(T["dur"], 10.0, 30.0, 20.0, 1.0, key="sl_dur")
    ns = st.sidebar.slider(T["noise"], 0.1, 5.0, 1.5, 0.1, key="sl_ns")
    fmap = {T["f1"]: "1", T["f2"]: "2", T["f3"]: "3", T["f4"]: "0"}
    fc = fmap[st.sidebar.selectbox(T["flt"], list(fmap.keys()), key=f"sb_flt_{active_lang}")]
    ft = st.sidebar.slider(T["ftime"], 3.0, dur - 3.0, 8.0, 0.5, key="sl_ft")

    dt = 0.02
    t_arr = np.linspace(0.0, float(dur), max(int(dur / dt), 10))
    ps, pz = Plant2(dt), Plant2(dt)
    pids, pidz = APID(dt, kp_b, ki_b, kd_b, False), APID(dt, kp_b, ki_b, kd_b, True)
    kf = KF1D(dt, 0.05, max(ns**2, 1e-4))
    rng = np.random.default_rng(42)

    ys, yz, zh, kfh, svh, kph = [], [], [], [], [], []
    sev, det = 0.0, None
    for t in t_arr:
        ld, nm, ag = 0.0, 1.0, 1.0
        if t >= ft and fc != "0":
            if fc == "1": ag = 0.35
            elif fc == "2": ld = -25.0
            elif fc == "3": ag, nm = 0.45, 3.2
        ps.g = pz.g = ag
        zs = ps.y + float(rng.normal(0.0, ns * nm))
        ys.append(ps.step(pids.out(sp, zs, 0.0), ld))
        zz = pz.y + float(rng.normal(0.0, ns * nm))
        ye, dye, nr = kf.step(zz)
        if t > 2.0 and (abs(sp - ye) > 4.5 or nr > thr):
            sev = min(1.0, sev + 0.04)
            if det is None and t >= ft: det = float(t)
        else:
            sev = max(0.0, sev - 0.01)
        yz.append(pz.step(pidz.out(sp, ye, dye, sev), ld))
        zh.append(zz); kfh.append(ye); svh.append(sev * 100.0); kph.append(pidz.kp)

    m = t_arr >= ft if np.any(t_arr >= ft) else np.ones_like(t_arr, dtype=bool)
    rs = float(np.sqrt(np.mean((sp - np.array(ys)[m]) ** 2)))
    rz = float(np.sqrt(np.mean((sp - np.array(yz)[m]) ** 2)))
    imp = max(0.0, ((rs - rz) / max(rs, 1e-6)) * 100.0)
    sup = max(0.0, (1.0 - np.std(np.array(kfh) - np.array(yz)) / max(np.std(np.array(zh) - np.array(yz)), 1e-6)) * 100.0)

    a, b, c, d = st.columns(4)
    a.metric(T["c1"], f"{rs:.2f}"); b.metric(T["c2"], f"{rz:.2f}", delta=f"-{imp:.1f}%"); c.metric(T["c3"], f"{sup:.1f}%")
    d.metric(T["c4"], f"{max(0.0, det - ft):.2f} s" if det is not None else T["none"])

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12)
    fig.add_trace(go.Scatter(x=t_arr, y=np.full_like(t_arr, sp), name=T["l_sp"], line=dict(color="#2B303A", dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=zh, name=T["l_ns"], mode="markers", marker=dict(size=3.5, color="rgba(122,86,0,0.55)")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=ys, name=T["l_fx"], line=dict(color="#A63A50", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=yz, name=T["l_zn"], line=dict(color="#1B7F5C", width=3)), row=1, col=1)
    if fc != "0":
        fig.add_vline(x=ft, line_width=2, line_dash="dot", line_color="#7A5600", row=1, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=svh, name=T["l_sv"], fill="tozeroy", line=dict(color="#7A5600")), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=kph, name=T["l_kp"], line=dict(color="#2B303A", width=2.4)), row=2, col=1)
    st.plotly_chart(draw_fig(fig, T["xt"], T["y1s"], T["y2s"]), use_container_width=True)

else:
    st.markdown(f'<div class="z-note">{T["csv_note"]}</div>', unsafe_allow_html=True)
    up = st.sidebar.file_uploader(T["up"], type=["csv"], key=f"fu_{active_lang}")
    fdt = st.sidebar.number_input(T["fdt"], 0.005, 1.0, 0.02, 0.005, key="ni_fdt")
    smp = make_sample()
    st.sidebar.download_button(T["dl"], smp.to_csv(index=False).encode(), "zino_sample.csv", "text/csv", key=f"dl_{active_lang}")
    df = pd.read_csv(up) if up is not None else smp
    ncols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not ncols: st.stop()
    mc = st.sidebar.selectbox(T["mcol"], ncols, index=ncols.index("measurement") if "measurement" in ncols else 0, key=f"sb_mc_{active_lang}")
    tc = st.sidebar.selectbox(T["tcol"], [T["auto"]] + [x for x in ncols if x != mc], index=0, key=f"sb_tc_{active_lang}")
    ok = df[mc].notna()
    zs = df.loc[ok, mc].to_numpy(dtype=float)
    if len(zs) < 5: st.stop()
    if tc != T["auto"]:
        ts = df.loc[ok, tc].to_numpy(dtype=float)
        df_t = np.diff(ts)
        dt = float(np.median(df_t[df_t > 0])) if np.any(df_t > 0) else float(fdt)
    else:
        dt = float(fdt)
        ts = np.arange(len(zs), dtype=float) * dt
    rv = max(float(np.var(np.diff(zs)) / 2.0), 1e-4)
    kf = KF1D(dt, 0.05, rv, float(zs[0]))
    pz = APID(dt, kp_b, ki_b, kd_b, True)
    kfh, rsh, kph = [], [], []
    sev = 0.0
    anom = 0
    for zv in zs:
        ye, dye, nr = kf.step(float(zv))
        if nr > thr:
            anom += 1
            sev = min(1.0, sev + 0.08)
        else:
            sev = max(0.0, sev - 0.02)
        _ = pz.out(sp, ye, dye, sev)
        kfh.append(ye); rsh.append(nr); kph.append(pz.kp)
    kfa = np.array(kfh, dtype=float)
    a, b, c, d = st.columns(4)
    a.metric(T["s1"], int(len(zs))); b.metric(T["s2"], f"{np.sqrt(np.mean((zs - sp) ** 2)):.2f}")
    c.metric(T["s3"], f"{np.sqrt(np.mean((kfa - sp) ** 2)):.2f}"); d.metric(T["s4"], int(anom))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12)
    fig.add_trace(go.Scatter(x=ts, y=zs, name=T["l_rw"], mode="lines+markers", marker=dict(size=3, color="rgba(122,86,0,0.55)"), line=dict(color="#7A5600", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts, y=kfa, name=T["l_kf"], line=dict(color="#1B7F5C", width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts, y=np.full_like(ts, sp), name=T["l_sp"], line=dict(color="#2B303A", dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=ts, y=rsh, name=T["l_rs"], line=dict(color="#7A5600", width=2.2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=ts, y=np.full_like(ts, thr), name=T["l_th"], line=dict(color="#A63A50", dash="dot")), row=2, col=1)
    fig.add_trace(go.Scatter(x=ts, y=kph, name=T["l_kp"], line=dict(color="#2B303A", width=2.4)), row=2, col=1)
    st.plotly_chart(draw_fig(fig, T["xt"], T["y1c"], T["y2c"]), use_container_width=True)
