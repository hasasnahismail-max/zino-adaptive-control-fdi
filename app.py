import base64
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="16" fill="#2B303A"/>
  <path d="M16 21 L24 11 L29 22 L36 10 L41 22 L49 13 L45 26 Z" fill="#7A5600"/>
  <path d="M12 40 Q22 26 32 40 T52 35" fill="none" stroke="#E8F8F0" stroke-width="4" stroke-linecap="round"/>
  <polygon points="46,42 53,48 46,54 39,48" fill="#E8F8F0" stroke="#7A5600" stroke-width="2"/>
</svg>"""

FAVICON_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(FAVICON_SVG.encode("utf-8")).decode("utf-8")
)

UNIQUE_EMBLEM_SVG = """<svg width="58" height="58" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
  <polygon points="32,2 59,17 59,47 32,62 5,47 5,17" fill="#E8F8F0" stroke="#7A5600" stroke-width="3"/>
  <path d="M17 22 L25 11 L30 23 L36 10 L41 23 L48 13 L44 26 Z" fill="#2B303A"/>
  <path d="M13 40 Q22 27 32 40 T51 35" fill="none" stroke="#A63A50" stroke-width="3.2" stroke-linecap="round"/>
  <polygon points="45,42 52,48 45,54 38,48" fill="#7A5600"/>
</svg>"""

TWIN_TOWERS_SVG = """<svg width="26" height="26" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
  <rect x="6" y="7" width="6" height="21" rx="1" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.4"/>
  <rect x="20" y="7" width="6" height="21" rx="1" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.4"/>
  <line x1="9" y1="2" x2="9" y2="7" stroke="#7A5600" stroke-width="1.6"/>
  <line x1="23" y1="2" x2="23" y2="7" stroke="#7A5600" stroke-width="1.6"/>
  <line x1="12" y1="17" x2="20" y2="17" stroke="#7A5600" stroke-width="2"/>
</svg>"""

RED_SQUARE_SVG = """<svg width="26" height="26" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
  <rect x="5" y="13" width="6" height="15" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.3"/>
  <polygon points="5,13 8,5 11,13" fill="#7A5600"/>
  <rect x="13" y="11" width="6" height="17" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.3"/>
  <path d="M13 11 Q16 4 19 11 Z" fill="#A63A50"/>
  <rect x="21" y="14" width="6" height="14" fill="#E8F8F0" stroke="#7A5600" stroke-width="1.3"/>
  <polygon points="21,14 24,7 27,14" fill="#7A5600"/>
</svg>"""

KAABA_SVG = """<svg width="26" height="26" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
  <rect x="6" y="7" width="20" height="20" rx="2" fill="#1F232B" stroke="#7A5600" stroke-width="1.6"/>
  <line x1="6" y1="13" x2="26" y2="13" stroke="#7A5600" stroke-width="2.4"/>
  <rect x="17" y="18" width="5" height="9" fill="none" stroke="#7A5600" stroke-width="1.4"/>
</svg>"""

st.set_page_config(
    page_title="ZINO Neuro-Adaptive Control & FDI",
    page_icon=FAVICON_URI,
    layout="wide",
)

if "lang" not in st.session_state:
    st.session_state.lang = "AR"

TRANSLATIONS = {
    "EN": {
        "dir": "ltr",
        "title": "ZINO Neuro-Adaptive Control & FDI Simulator",
        "subtitle": "Second-Order Plant • Discrete Kalman Filter • Fault Detection & Isolation • CSV Replay",
        "lang_picker_label": "Interface Language & Landmark",
        "sidebar_header": "Control & Replay Panel",
        "mode_label": "Operating Mode",
        "mode_csv": "CSV Data Replay",
        "mode_sim": "Synthetic Simulation",
        "setpoint": "Target Setpoint",
        "res_thresh": "Residual Anomaly Threshold",
        "kp": "Base Kp",
        "ki": "Base Ki",
        "kd": "Base Kd",
        "sim_note": "Synthetic Simulation — Computed automatically from simulation parameters below",
        "sim_dur": "Simulation Duration (s)",
        "noise_std": "Sensor Noise StdDev (σ)",
        "fault_type": "Fault Scenario",
        "fault_1": "Actuator Degradation (-65%)",
        "fault_2": "Load Shock (-25 N)",
        "fault_3": "Noise Burst + Actuator Loss",
        "fault_4": "Nominal (No Fault)",
        "fault_time": "Fault Injection Time (s)",
        "m_fixed_rmse": "Fixed PID RMSE",
        "m_zino_rmse": "ZINO Adaptive RMSE",
        "m_kalman_sup": "Kalman Suppression",
        "m_fdi_lat": "FDI Latency",
        "none_flag": "None",
        "csv_note": "CSV Data Replay — Upload a sensor CSV log or download the sample log to inspect real/logged series",
        "upload_csv": "Upload CSV File",
        "fallback_dt": "Fallback dt (s)",
        "download_sample": "Download Sample CSV",
        "csv_read_err": "Could not read CSV file:",
        "no_num_err": "CSV has no numeric columns.",
        "meas_col": "Measurement Column",
        "time_col": "Time Column",
        "auto_dt": "Auto-generate from dt",
        "min_rows_err": "Need at least 5 valid numeric points.",
        "m_samples": "Samples",
        "m_raw_rmse": "Raw RMSE",
        "m_kf_rmse": "Kalman RMSE",
        "m_anomalies": "Anomalies",
        "x_time": "Time (seconds)",
        "y_state_sim": "Physical State",
        "y_sev_gain": "Severity (%) / Gain",
        "y_state_csv": "Signal / State",
        "y_res_gain": "Residual / Gain",
        "l_setpoint": "Setpoint",
        "l_noisy": "Noisy Sensor",
        "l_fixed": "Fixed PID",
        "l_zino": "ZINO Adaptive",
        "l_sev": "Fault Severity (%)",
        "l_kp": "Adaptive Kp(t)",
        "l_raw_csv": "Raw CSV",
        "l_kf_est": "Kalman Estimate",
        "l_res": "Residual",
        "l_thresh": "Threshold",
    },
    "RU": {
        "dir": "ltr",
        "title": "ZINO Neuro-Adaptive Control & FDI Simulator",
        "subtitle": "Модель 2-го порядка • Дискретный фильтр Калмана • Обнаружение и изоляция отказов • CSV Replay",
        "lang_picker_label": "Язык интерфейса и символ",
        "sidebar_header": "Панель управления и Replay",
        "mode_label": "Режим работы",
        "mode_csv": "Воспроизведение CSV",
        "mode_sim": "Синтетическая симуляция",
        "setpoint": "Целевое значение (Setpoint)",
        "res_thresh": "Порог невязки аномалии",
        "kp": "Базовый Kp",
        "ki": "Базовый Ki",
        "kd": "Базовый Kd",
        "sim_note": "Синтетическая симуляция — рассчитывается автоматически по заданным параметрам",
        "sim_dur": "Длительность (с)",
        "noise_std": "Шум датчика (σ)",
        "fault_type": "Сценарий отказа",
        "fault_1": "Деградация привода (-65%)",
        "fault_2": "Удар нагрузки (-25 Н)",
        "fault_3": "Всплеск шума + потеря привода",
        "fault_4": "Номинальный режим (без отказа)",
        "fault_time": "Время возникновения отказа (с)",
        "m_fixed_rmse": "RMSE классического PID",
        "m_zino_rmse": "RMSE адаптивного ZINO",
        "m_kalman_sup": "Подавление шума Калмана",
        "m_fdi_lat": "Задержка FDI",
        "none_flag": "Нет",
        "csv_note": "Воспроизведение CSV — загрузите CSV-лог датчика или скачайте пример для анализа",
        "upload_csv": "Загрузить CSV-файл",
        "fallback_dt": "Шаг dt по умолчанию (с)",
        "download_sample": "Скачать пример CSV",
        "csv_read_err": "Не удалось прочитать CSV-файл:",
        "no_num_err": "В CSV нет числовых столбцов.",
        "meas_col": "Столбец измерений",
        "time_col": "Столбец времени",
        "auto_dt": "Автоматически из dt",
        "min_rows_err": "Нужно минимум 5 числовых точек.",
        "m_samples": "Отсчётов",
        "m_raw_rmse": "RMSE исходного сигнала",
        "m_kf_rmse": "RMSE оценки Калмана",
        "m_anomalies": "Аномалий",
        "x_time": "Время (секунды)",
        "y_state_sim": "Состояние объекта",
        "y_sev_gain": "Тяжесть (%) / Коэфф.",
        "y_state_csv": "Сигнал / Состояние",
        "y_res_gain": "Невязка / Коэфф.",
        "l_setpoint": "Уставка",
        "l_noisy": "Зашумлённый датчик",
        "l_fixed": "Фиксированный PID",
        "l_zino": "Адаптивный ZINO",
        "l_sev": "Тяжесть отказа (%)",
        "l_kp": "Адаптивный Kp(t)",
        "l_raw_csv": "Исходный CSV",
        "l_kf_est": "Оценка Калмана",
        "l_res": "Невязка",
        "l_thresh": "Порог",
    },
    "AR": {
        "dir": "rtl",
        "title": "ZINO Neuro-Adaptive Control & FDI Simulator",
        "subtitle": "نموذج مرتبة ثانية • مرشح كالمان المنفصل • كشف وعزل الأعطال • إعادة تشغيل CSV",
        "lang_picker_label": "لغة الواجهة والرمز",
        "sidebar_header": "لوحة التحكم وإعادة التشغيل",
        "mode_label": "وضع التشغيل",
        "mode_csv": "إعادة تشغيل بيانات CSV",
        "mode_sim": "محاكاة اصطناعية",
        "setpoint": "نقطة الضبط المستهدفة",
        "res_thresh": "عتبة شذوذ الباقي",
        "kp": "أساس Kp",
        "ki": "أساس Ki",
        "kd": "أساس Kd",
        "sim_note": "محاكاة اصطناعية — تُحسب تلقائياً بناءً على إعدادات المحاكاة أدناه",
        "sim_dur": "مدة المحاكاة (ثانية)",
        "noise_std": "انحراف ضوضاء المستشعر (σ)",
        "fault_type": "سيناريو العطل",
        "fault_1": "تدهور المشغّل (-65%)",
        "fault_2": "صدمة حمل (-25 نيوتن)",
        "fault_3": "اندفاع ضوضاء + فقدان المشغّل",
        "fault_4": "تشغيل اسمي (بدون عطل)",
        "fault_time": "زمن حدوث العطل (ثانية)",
        "m_fixed_rmse": "خطأ PID الثابت (RMSE)",
        "m_zino_rmse": "خطأ ZINO التكيفي (RMSE)",
        "m_kalman_sup": "كبح ضوضاء كالمان",
        "m_fdi_lat": "زمن اكتشاف العطل",
        "none_flag": "لا يوجد",
        "csv_note": "إعادة تشغيل CSV — ارفع ملف CSV لقراءات مستشعر أو حمّل العينة الجاهزة للفحص",
        "upload_csv": "رفع ملف CSV",
        "fallback_dt": "الخطوة الزمنية الافتراضية dt (ثانية)",
        "download_sample": "تنزيل ملف CSV تجريبي",
        "csv_read_err": "تعذر قراءة ملف CSV:",
        "no_num_err": "ملف CSV لا يحتوي على أعمدة رقمية.",
        "meas_col": "عمود القياس",
        "time_col": "عمود الزمن",
        "auto_dt": "توليد تلقائي من dt",
        "min_rows_err": "يلزم وجود 5 نقاط رقمية صالحة على الأقل.",
        "m_samples": "عدد العينات",
        "m_raw_rmse": "خطأ القراءة الخام",
        "m_kf_rmse": "خطأ تقدير كالمان",
        "m_anomalies": "حالات الشذوذ",
        "x_time": "الزمن (ثوانٍ)",
        "y_state_sim": "الحالة الفيزيائية",
        "y_sev_gain": "شدة العطل (%) / الكسب",
        "y_state_csv": "الإشارة / الحالة",
        "y_res_gain": "الباقي / الكسب",
        "l_setpoint": "نقطة الضبط",
        "l_noisy": "مستشعر مشوّش",
        "l_fixed": "PID ثابت",
        "l_zino": "ZINO التكيفي",
        "l_sev": "شدة العطل (%)",
        "l_kp": "الكسب التكيفي Kp(t)",
        "l_raw_csv": "بيانات CSV الخام",
        "l_kf_est": "تقدير كالمان",
        "l_res": "الباقي المعياري",
        "l_thresh": "العتبة",
    },
}

T = TRANSLATIONS[st.session_state.lang]

st.markdown(
    f"""
<style>
    .stApp {{
        background-color: #2B303A;
        color: #E8F8F0;
        direction: {T["dir"]};
    }}
    .stApp > header {{
        background-color: #2B303A;
    }}
    section[data-testid="stSidebar"] {{
        background-color: #22262E;
        border-right: 2px solid #7A5600;
        direction: {T["dir"]};
    }}
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div {{
        color: #E8F8F0;
    }}
    section[data-testid="stSidebar"] input {{
        background-color: #E8F8F0 !important;
        color: #1F2421 !important;
        font-weight: 700 !important;
    }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
        background-color: #E8F8F0 !important;
        color: #1F2421 !important;
        font-weight: 700 !important;
    }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] span {{
        color: #1F2421 !important;
    }}
    section[data-testid="stSidebar"] button {{
        background-color: #E8F8F0 !important;
        color: #22262E !important;
        border: 2px solid #7A5600 !important;
        font-weight: 700 !important;
    }}
    .zino-header-card {{
        background: linear-gradient(135deg, #383E4A 0%, #232730 100%);
        border: 2px solid #7A5600;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }}
    .zino-top {{
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 8px;
    }}
    .zino-title {{
        font-size: 24px;
        font-weight: 800;
        color: #E8F8F0;
        margin: 0;
        line-height: 1.25;
    }}
    .zino-sub {{
        font-size: 13px;
        color: #E8F8F0;
        opacity: 0.9;
        margin: 4px 0 12px 0;
    }}
    .zino-author {{
        display: inline-block;
        background-color: #E8F8F0;
        color: #A63A50;
        font-weight: 800;
        font-size: 13.5px;
        padding: 5px 14px;
        border-radius: 7px;
        border-left: 5px solid #7A5600;
    }}
    .zino-lang-bar {{
        background-color: #383E4A;
        border: 1.5px solid #7A5600;
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 14px;
    }}
    .zino-lang-caption {{
        color: #E8F8F0;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 8px;
    }}
    .zino-landmark-pill {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background-color: #2B303A;
        color: #E8F8F0;
        border: 1px solid #7A5600;
        border-radius: 8px;
        padding: 5px 10px;
        margin: 0 6px 6px 0;
        font-size: 12.5px;
        font-weight: 600;
    }}
    .zino-mode-bar {{
        background-color: #E8F8F0;
        color: #7A5600;
        border-left: 6px solid #7A5600;
        border-radius: 10px;
        padding: 11px 16px;
        font-weight: 700;
        font-size: 13.5px;
        margin-bottom: 16px;
    }}
    div[data-testid="stMetric"] {{
        background-color: #E8F8F0;
        border: 2px solid #7A5600;
        border-radius: 12px;
        padding: 14px 16px;
    }}
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
        color: #22262E !important;
    }}
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {{
        color: #7A5600 !important;
    }}
    div[data-testid="stAlert"] {{
        background-color: #E8F8F0;
        color: #22262E;
        border: 2px solid #7A5600;
    }}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<div class="zino-header-card">
    <div class="zino-top">
        <div>{UNIQUE_EMBLEM_SVG}</div>
        <div class="zino-title">{T["title"]}</div>
    </div>
    <div class="zino-sub">{T["subtitle"]}</div>
    <div class="zino-author">Ismail Hasasna</div>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<div class="zino-lang-bar">
    <div class="zino-lang-caption">{T["lang_picker_label"]}</div>
    <div>
        <span class="zino-landmark-pill">{TWIN_TOWERS_SVG}<span>English (KL Twin Towers)</span></span>
        <span class="zino-landmark-pill">{RED_SQUARE_SVG}<span>Русский (Красная площадь)</span></span>
        <span class="zino-landmark-pill">{KAABA_SVG}<span>العربية (الكعبة المشرفة)</span></span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

b_en, b_ru, b_ar = st.columns(3)
if b_en.button("EN — English", use_container_width=True, key="btn_lang_en"):
    st.session_state.lang = "EN"
    st.rerun()
if b_ru.button("RU — Русский", use_container_width=True, key="btn_lang_ru"):
    st.session_state.lang = "RU"
    st.rerun()
if b_ar.button("AR — العربية", use_container_width=True, key="btn_lang_ar"):
    st.session_state.lang = "AR"
    st.rerun()


class KalmanFilter1D:
    def __init__(self, dt, process_var, measurement_var, initial_state=0.0):
        self.dt = max(float(dt), 1e-4)
        self.x = np.array([[float(initial_state)], [0.0]], dtype=float)
        self.F = np.array([[1.0, self.dt], [0.0, 1.0]], dtype=float)
        self.H = np.array([[1.0, 0.0]], dtype=float)
        self.Q = max(float(process_var), 1e-7) * np.array(
            [[0.25 * self.dt**4, 0.5 * self.dt**3], [0.5 * self.dt**3, self.dt**2]],
            dtype=float,
        )
        self.R = np.array([[max(float(measurement_var), 1e-6)]], dtype=float)
        self.P = np.eye(2, dtype=float)

    def step(self, z):
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q
        y = np.array([[float(z)]], dtype=float) - (self.H @ x_pred)
        S = float((self.H @ P_pred @ self.H.T + self.R)[0, 0])
        s_safe = max(S, 1e-9)
        K = (P_pred @ self.H.T) / s_safe
        self.x = x_pred + K @ y
        self.P = (np.eye(2, dtype=float) - K @ self.H) @ P_pred
        res = float(abs(y[0, 0]) / np.sqrt(s_safe))
        return float(self.x[0, 0]), float(self.x[1, 0]), res


class SecondOrderPlant:
    def __init__(self, dt, mass=1.2, damping=0.8, stiffness=0.5, actuator_gain=1.0):
        self.dt = max(float(dt), 1e-4)
        self.mass = max(float(mass), 1e-3)
        self.damping = float(damping)
        self.stiffness = float(stiffness)
        self.actuator_gain = float(actuator_gain)
        self.y = 0.0
        self.dy = 0.0

    def step(self, u, load_disturbance=0.0):
        u_c = float(np.clip(u, -50.0, 50.0))
        ddy = (
            self.actuator_gain * u_c
            + float(load_disturbance)
            - self.damping * self.dy
            - self.stiffness * self.y
        ) / self.mass
        self.dy += ddy * self.dt
        self.y += self.dy * self.dt
        return float(self.y)


class AdaptivePIDController:
    def __init__(self, dt, kp, ki, kd, adaptive=True):
        self.dt = max(float(dt), 1e-4)
        self.kp_base, self.ki_base, self.kd_base = float(kp), float(ki), float(kd)
        self.kp, self.ki, self.kd = self.kp_base, self.ki_base, self.kd_base
        self.adaptive = bool(adaptive)
        self.integral = 0.0
        self.prev_error = 0.0
        self.factor = 1.0

    def compute(self, setpoint, measured_state, state_rate, fault_severity=0.0):
        err = float(setpoint) - float(measured_state)
        sev = float(np.clip(fault_severity, 0.0, 1.0))
        if self.adaptive:
            target = 1.0 + 1.45 * sev + 0.15 * np.tanh(abs(err) / 10.0)
            self.factor += 0.08 * (target - self.factor)
            self.kp = self.kp_base * self.factor
            self.ki = self.ki_base * (1.0 + 1.8 * sev)
            self.kd = self.kd_base * np.sqrt(max(self.factor, 1e-4))
        else:
            self.kp, self.ki, self.kd = self.kp_base, self.ki_base, self.kd_base
        self.integral = float(np.clip(self.integral + err * self.dt, -30.0, 30.0))
        deriv = -float(state_rate) if self.adaptive else (err - self.prev_error) / self.dt
        self.prev_error = err
        return float(self.kp * err + self.ki * self.integral + self.kd * deriv)


def sample_csv_df(dt=0.02, duration=20.0):
    steps = max(int(duration / max(dt, 1e-4)), 20)
    t = np.linspace(0.0, float(duration), steps)
    rng = np.random.default_rng(101)
    y = 55.0 * (1.0 - np.exp(-t / 1.8)) + rng.normal(0.0, 1.4, size=steps)
    y = np.where(t >= 9.0, y - 14.0, y)
    idx = int(13.5 / max(dt, 1e-4))
    if 0 <= idx < steps:
        y[idx : min(steps, idx + 4)] += 22.0
    return pd.DataFrame({"time": np.round(t, 4), "measurement": np.round(y, 4)})


def style_fig(fig, x_label, y1_label, y2_label):
    fig.update_layout(
        height=620,
        template="plotly_dark",
        paper_bgcolor="#22262E",
        plot_bgcolor="#E8F8F0",
        font=dict(color="#E8F8F0"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            bgcolor="#2B303A",
            bordercolor="#7A5600",
            borderwidth=1.5,
            font=dict(color="#E8F8F0"),
        ),
        margin=dict(t=105, r=20, b=50, l=60),
    )
    fig.update_xaxes(
        title_text=x_label,
        gridcolor="rgba(43,48,58,0.18)",
        tickfont=dict(color="#22262E"),
        title_font=dict(color="#E8F8F0"),
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text=y1_label,
        gridcolor="rgba(43,48,5
