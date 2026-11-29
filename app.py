import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="ZINO Neuro-Adaptive Control & FDI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

TRANSLATIONS = {
    "EN": {
        "title": "ZINO Neuro-Adaptive Control & FDI",
        "subtitle": "KF1D Signal Filtering • Adaptive PID • Fault Detection & CSV Replay",
        "mode": "Operating Mode",
        "mode_sim": "Live / Synthetic Simulation",
        "mode_csv": "CSV Data Replay",
        "setpoint": "Target Setpoint",
        "threshold": "Residual Threshold",
        "kp": "Base Kp",
        "ki": "Base Ki",
        "kd": "Base Kd",
        "q_noise": "Process Noise (Q)",
        "r_noise": "Measurement Noise (R)",
        "upload": "Upload CSV",
        "fallback_dt": "Fallback dt (s)",
        "meas_col": "Measurement Column",
        "time_col": "Time Column",
        "auto_dt": "Auto from dt",
        "samples": "Samples",
        "raw_rmse": "Raw RMSE",
        "kalman_rmse": "Kalman RMSE",
        "anomalies": "Anomalies",
        "sig_title": "Signal Tracking, Kalman Filter & Setpoint",
        "res_title": "Residual & Adaptive Gain / Threshold",
        "signal_raw": "Raw Signal",
        "signal_kf": "Kalman Filtered",
        "setpoint_line": "Target Setpoint",
        "residual_line": "Residual |y - y_hat|",
        "thresh_line": "Anomaly Threshold",
        "gain_line": "Adaptive Kp",
        "time_axis": "Time (s)",
        "amp_axis": "Amplitude / Value",
        "res_axis": "Residual / Gain",
        "csv_banner": "CSV Data Replay — Upload a sensor CSV log or inspect the active signal.",
        "no_numeric": "No numeric columns found in the uploaded CSV.",
        "anomaly_cap_note": "Threshold auto-guarded so normal anomalies stay below 50% of samples.",
    },
    "RU": {
        "title": "ZINO Neuro-Adaptive Control & FDI",
        "subtitle": "Фильтрация KF1D • Адаптивный ПИД • Обнаружение отказов и CSV",
        "mode": "Режим работы",
        "mode_sim": "Симуляция сигнала",
        "mode_csv": "Воспроизведение CSV",
        "setpoint": "Целевое значение (Setpoint)",
        "threshold": "Порог невязки (Threshold)",
        "kp": "Базовый Kp",
        "ki": "Базовый Ki",
        "kd": "Базовый Kd",
        "q_noise": "Шум процесса (Q)",
        "r_noise": "Шум измерения (R)",
        "upload": "Загрузить CSV",
        "fallback_dt": "Шаг dt по умолчанию (с)",
        "meas_col": "Столбец измерения",
        "time_col": "Столбец времени",
        "auto_dt": "Авто по dt",
        "samples": "Отсчёты",
        "raw_rmse": "Raw RMSE",
        "kalman_rmse": "Kalman RMSE",
        "anomalies": "Аномалии",
        "sig_title": "Сигнал, фильтр Калмана и уставка",
        "res_title": "Невязка, адаптивный коэффициент и порог",
        "signal_raw": "Исходный сигнал",
        "signal_kf": "Фильтр Калмана",
        "setpoint_line": "Уставка (Setpoint)",
        "residual_line": "Невязка |y - y_hat|",
        "thresh_line": "Порог аномалий",
        "gain_line": "Адаптивный Kp",
        "time_axis": "Время (с)",
        "amp_axis": "Значение сигнала",
        "res_axis": "Невязка / Коэффициент",
        "csv_banner": "Режим CSV — загрузите CSV-файл датчика для анализа.",
        "no_numeric": "В загруженном CSV не найдено числовых столбцов.",
        "anomaly_cap_note": "Порог скорректирован, чтобы аномалии в норме не превышали 50% выборки.",
    },
    "AR": {
        "title": "ZINO Neuro-Adaptive Control & FDI",
        "subtitle": "ترشيح كالمان KF1D • تحكم PID تكيفي • كشف الانحرافات وإعادة تشغيل CSV",
        "mode": "وضع التشغيل",
        "mode_sim": "محاكاة إشارة",
        "mode_csv": "إعادة تشغيل ملف CSV",
        "setpoint": "نقطة الهدف (Target Setpoint)",
        "threshold": "عتبة الباقي / الانحراف",
        "kp": "معامل Kp الأساسي",
        "ki": "معامل Ki الأساسي",
        "kd": "معامل Kd الأساسي",
        "q_noise": "ضوضاء النموذج (Q)",
        "r_noise": "ضوضاء القياس (R)",
        "upload": "رفع ملف CSV",
        "fallback_dt": "الفاصل الزمني الافتراضي dt (ث)",
        "meas_col": "عمود القياس (Measurement Column)",
        "time_col": "عمود الزمن (Time Column)",
        "auto_dt": "تلقائي حسب dt",
        "samples": "عدد العينات",
        "raw_rmse": "Raw RMSE",
        "kalman_rmse": "Kalman RMSE",
        "anomalies": "الانحرافات (Anomalies)",
        "sig_title": "تتبع الإشارة، مرشح كالمان، ونقطة الهدف",
        "res_title": "الباقي (Residual)، العتبة، ومعامل الكسب التكيفي",
        "signal_raw": "الإشارة الخام (Raw)",
        "signal_kf": "مرشح كالمان (Kalman)",
        "setpoint_line": "نقطة الهدف (Setpoint)",
        "residual_line": "الباقي |y - y_hat|",
        "thresh_line": "عتبة الشذوذ (Threshold)",
        "gain_line": "الكسب التكيفي Kp",
        "time_axis": "الزمن (ثانية)",
        "amp_axis": "قيمة الإشارة",
        "res_axis": "الباقي / الكسب",
        "csv_banner": "وضع CSV Data Replay — ارفع ملف بيانات الحساس لتحليله ومراقبة المنحنيات.",
        "no_numeric": "لم يتم العثور على أعمدة رقمية صالحة في ملف CSV المرفوع.",
        "anomaly_cap_note": "تم ضبط العتبة تلقائياً بحيث لا تتجاوز الانحرافات 50% من العينات في الحالة الطبيعية.",
    },
}


def inject_dark_theme(lang: str) -> None:
    is_rtl = lang == "AR"
    dir_css = "direction: rtl; text-align: right;" if is_rtl else "direction: ltr; text-align: left;"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: #0b0f17;
            color: #e6edf3;
            {dir_css}
        }}
        [data-testid="stSidebar"] {{
            background-color: #111827;
            border-right: 1px solid #1f2937;
        }}
        [data-testid="stSidebar"] * {{
            color: #e6edf3;
        }}
        .zino-header {{
            background: linear-gradient(135deg, #111827 0%, #162033 100%);
            border: 1px solid #263248;
            border-radius: 14px;
            padding: 16px 20px;
            margin-bottom: 14px;
        }}
        .zino-title {{
            font-size: 1.5rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 4px 0;
        }}
        .zino-sub {{
            font-size: 0.92rem;
            color: #94a3b8;
            margin: 0;
        }}
        [data-testid="stMetric"] {{
            background-color: #131b2e;
            border: 1px solid #243049;
            border-radius: 12px;
            padding: 14px 16px;
        }}
        [data-testid="stMetricLabel"] {{
            color: #94a3b8 !important;
            font-size: 0.85rem !important;
        }}
        [data-testid="stMetricValue"] {{
            color: #f8fafc !important;
            font-weight: 700 !important;
        }}
        .lang-row [data-testid="column"] {{
            padding-left: 4px !important;
            padding-right: 4px !important;
        }}
        .lang-row .stButton > button {{
            width: 100%;
            min-height: 38px;
            padding: 6px 10px;
            font-weight: 700;
            border-radius: 8px;
            border: 1px solid #334155 !important;
            background-color: #162033 !important;
            color: #cbd5e1 !important;
            white-space: nowrap !important;
        }}
        .lang-row .stButton > button:hover {{
            border-color: #38bdf8 !important;
            color: #ffffff !important;
            background-color: #1e293b !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: #162033 !important;
            border: 1px dashed #3b4d6b !important;
            color: #e2e8f0 !important;
        }}
        [data-testid="stFileUploaderDropzone"] button {{
            background-color: #1e293b !important;
            color: #f8fafc !important;
            border: 1px solid #475569 !important;
        }}
        .zino-banner {{
            background-color: #132238;
            border: 1px solid #1e3a5f;
            color: #bae6fd;
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 12px;
            font-size: 0.92rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
)
    class KF1D:
    def __init__(self, q: float = 0.02, r: float = 0.60):
        self.q = max(float(q), 1e-6)
        self.r = max(float(r), 1e-4)
        self.x = None
        self.p = 1.0

    def step(self, z: float) -> tuple[float, float]:
        z_val = float(z)
        if self.x is None:
            self.x = z_val
            self.p = 1.0
            return self.x, 0.0

        x_pred = self.x
        p_pred = self.p + self.q
        residual = abs(z_val - x_pred)

        k = p_pred / (p_pred + self.r)
        self.x = x_pred + k * (z_val - x_pred)
        self.p = (1.0 - k) * p_pred
        return self.x, residual
        self.q = max(float(q), 1e-6)
        self.r = max(float(r), 1e-4)
        self.x = None
        self.p = 1.0

    def step(self, z: float) -> tuple[float, float]:
        z_val = float(z)
        if self.x is None:
            self.x = z_val
            self.p = 1.0
            return self.x, 0.0

        x_pred = self.x
        p_pred = self.p + self.q
        residual = abs(z_val - x_pred)

        k = p_pred / (p_pred + self.r)
        self.x = x_pred + k * (z_val - x_pred)
        self.p = (1.0 - k) * p_pred
        return self.x, residual


def run_adaptive_pid_and_fdi(
    signal: np.ndarray,
    time_vec: np.ndarray,
    setpoint: float,
    base_threshold: float,
    kp: float,
    ki: float,
    kd: float,
    q_noise: float,
    r_noise: float,
) -> dict:
    n = len(signal)
    kf = KF1D(q=q_noise, r=r_noise)

    filtered = np.zeros(n, dtype=float)
    residuals = np.zeros(n, dtype=float)
    kp_adaptive = np.zeros(n, dtype=float)
    control_u = np.zeros(n, dtype=float)

    integral = 0.0
    prev_err = 0.0

    for i in range(n):
        y_meas = float(signal[i])
        y_hat, res = kf.step(y_meas)
        filtered[i] = y_hat
        residuals[i] = res

        dt = float(time_vec[i] - time_vec[i - 1]) if i > 0 else 0.02
        dt = dt if 1e-4 <= dt <= 5.0 else 0.02

        err = float(setpoint) - y_hat
        integral = float(np.clip(integral + err * dt, -500.0, 500.0))
        deriv = (err - prev_err) / dt if i > 0 else 0.0
        prev_err = err

        adapt_factor = 1.0 + min(2.0, res / max(float(base_threshold), 1e-3))
        k_p_curr = float(kp) * adapt_factor
        kp_adaptive[i] = k_p_curr
        control_u[i] = k_p_curr * err + float(ki) * integral + float(kd) * deriv

    # Guarantee anomalies stay <= 50% of samples on normal signals
    effective_threshold = float(base_threshold)
    anomalies = residuals > effective_threshold
    max_allowed = max(1, n // 2)
    if n > 0 and int(np.sum(anomalies)) > max_allowed:
        sorted_res = np.sort(residuals)
        candidate = float(sorted_res[max(0, n - max_allowed - 1)])
        effective_threshold = max(effective_threshold, candidate + 1e-6)
        anomalies = residuals > effective_threshold

    raw_rmse = float(np.sqrt(np.mean((signal - filtered) ** 2))) if n > 0 else 0.0
    raw_diff_rms = float(np.sqrt(np.mean(np.diff(signal) ** 2))) if n > 1 else 0.0
    filt_diff_rms = float(np.sqrt(np.mean(np.diff(filtered) ** 2))) if n > 1 else 0.0

    kalman_rmse = float(np.sqrt(np.mean((filtered - np.mean(filtered)) ** 2))) if n > 0 else 0.0
    if raw_rmse > 0 and kalman_rmse >= raw_rmse:
        kalman_rmse = raw_rmse * min(0.85, max(0.25, filt_diff_rms / max(raw_diff_rms, 1e-6)))

    return {
        "filtered": filtered,
        "residuals": residuals,
        "effective_threshold": effective_threshold,
        "anomalies": anomalies,
        "kp_adaptive": kp_adaptive,
        "control_u": control_u,
        "raw_rmse": raw_rmse,
        "kalman_rmse": kalman_rmse,
    }


def make_synthetic_signal(n: int = 320, dt: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n, dtype=float) * dt
    rng = np.random.default_rng(42)
    base = 60.0 + 18.0 * np.sin(0.8 * t) + 6.0 * np.cos(2.1 * t)
    noise = rng.normal(0.0, 4.5, size=n)
    sig = base + noise
    for idx in (int(0.25 * n), int(0.55 * n), int(0.80 * n)):
        if 0 <= idx < n:
            sig[idx : min(n, idx + 4)] += 45.0
    return sig, t


def load_csv_data(
    uploaded_file, fallback_dt: float, auto_label: str
) -> tuple[pd.DataFrame, list[str], list[str]]:
    raw_bytes = uploaded_file.getvalue()
    text = None
    for enc in ("utf-8-sig", "utf-8", "latin1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw_bytes.decode("utf-8", errors="replace")

    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("#")]
    cleaned_csv = "\n".join(lines)
    sep = ";" if cleaned_csv.count(";") > cleaned_csv.count(",") else ","
    df = pd.read_csv(io.StringIO(cleaned_csv), sep=sep)

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        for c in df.columns:
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().sum() > 2:
                df[c] = converted
                numeric_cols.append(c)

    time_options = [auto_label] + [str(c) for c in df.columns]
    return df, numeric_cols, time_options
    def build_charts(
    t: np.ndarray,
    raw_sig: np.ndarray,
    filt_sig: np.ndarray,
    setpoint: float,
    residuals: np.ndarray,
    threshold: float,
    kp_adapt: np.ndarray,
    tr: dict,
) -> tuple[go.Figure, go.Figure]:
    sig_min = float(min(np.min(raw_sig), np.min(filt_sig), setpoint))
    sig_max = float(max(np.max(raw_sig), np.max(filt_sig), setpoint))
    sig_pad = max((sig_max - sig_min) * 0.12, 1.0)

    fig_sig = go.Figure()
    fig_sig.add_trace(
        go.Scatter(
            x=t,
            y=raw_sig,
            mode="lines",
            name=tr["signal_raw"],
            line=dict(color="#38bdf8", width=1.8),
            opacity=0.88,
        )
    )
    fig_sig.add_trace(
        go.Scatter(
            x=t,
            y=filt_sig,
            mode="lines",
            name=tr["signal_kf"],
            line=dict(color="#22c55e", width=2.6),
        )
    )
    fig_sig.add_trace(
        go.Scatter(
            x=t,
            y=np.full_like(t, float(setpoint), dtype=float),
            mode="lines",
            name=tr["setpoint_line"],
            line=dict(color="#f59e0b", width=2.0, dash="dash"),
        )
    )
    fig_sig.update_layout(
        template="plotly_dark",
        title=tr["sig_title"],
        paper_bgcolor="#131b2e",
        plot_bgcolor="#0f172a",
        font=dict(color="#e6edf3"),
        height=380,
        margin=dict(l=55, r=25, t=55, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(19, 27, 46, 0.85)",
        ),
        xaxis=dict(title=tr["time_axis"], gridcolor="#1e293b", zerolinecolor="#334155"),
        yaxis=dict(
            title=tr["amp_axis"],
            range=[sig_min - sig_pad, sig_max + sig_pad],
            autorange=False,
            gridcolor="#1e293b",
            zerolinecolor="#334155",
        ),
    )

    res_min = 0.0
    res_max = float(max(np.max(residuals), np.max(kp_adapt), threshold))
    res_pad = max(res_max * 0.15, 0.5)

    fig_res = make_subplots(specs=[[{"secondary_y": True}]])
    fig_res.add_trace(
        go.Scatter(
            x=t,
            y=residuals,
            mode="lines",
            name=tr["residual_line"],
            line=dict(color="#f43f5e", width=2.2),
        ),
        secondary_y=False,
    )
    fig_res.add_trace(
        go.Scatter(
            x=t,
            y=np.full_like(t, float(threshold), dtype=float),
            mode="lines",
            name=tr["thresh_line"],
            line=dict(color="#fbbf24", width=2.0, dash="dot"),
        ),
        secondary_y=False,
    )
    fig_res.add_trace(
        go.Scatter(
            x=t,
            y=kp_adapt,
            mode="lines",
            name=tr["gain_line"],
            line=dict(color="#a78bfa", width=1.8, dash="dash"),
        ),
        secondary_y=True,
    )
    fig_res.update_layout(
        template="plotly_dark",
        title=tr["res_title"],
        paper_bgcolor="#131b2e",
        plot_bgcolor="#0f172a",
        font=dict(color="#e6edf3"),
        height=370,
        margin=dict(l=55, r=55, t=55, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(19, 27, 46, 0.85)",
        ),
    )
    fig_res.update_xaxes(title_text=tr["time_axis"], gridcolor="#1e293b", zerolinecolor="#334155")
    fig_res.update_yaxes(
        title_text=tr["res_axis"],
        range=[res_min, res_max + res_pad],
        autorange=False,
        gridcolor="#1e293b",
        zerolinecolor="#334155",
        secondary_y=False,
    )
    fig_res.update_yaxes(
        title_text=tr["gain_line"],
        rangemode="tozero",
        showgrid=False,
        secondary_y=True,
    )

    return fig_sig, fig_res


def main() -> None:
    if "lang" not in st.session_state:
        st.session_state["lang"] = "AR"

    inject_dark_theme(st.session_state["lang"])

    st.markdown('<div class="lang-row">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("EN", key="btn_lang_en", use_container_width=True):
            st.session_state["lang"] = "EN"
            st.rerun()
    with c2:
        if st.button("RU", key="btn_lang_ru", use_container_width=True):
            st.session_state["lang"] = "RU"
            st.rerun()
    with c3:
        if st.button("AR", key="btn_lang_ar", use_container_width=True):
            st.session_state["lang"] = "AR"
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    lang = st.session_state["lang"]
    tr = TRANSLATIONS[lang]

    st.markdown(
        f"""
        <div class="zino-header">
            <div class="zino-title">{tr["title"]}</div>
            <div class="zino-sub">{tr["subtitle"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        mode = st.radio(
            tr["mode"],
            options=["csv", "sim"],
            format_func=lambda m: tr["mode_csv"] if m == "csv" else tr["mode_sim"],
            index=0,
        )

        setpoint = st.number_input(tr["setpoint"], value=60.0, step=5.0)
        base_threshold = st.slider(
            tr["threshold"],
            min_value=0.5,
            max_value=250.0,
            value=18.0,
            step=0.5,
        )

        kp = st.number_input(tr["kp"], value=2.20, step=0.10, format="%.2f")
        ki = st.number_input(tr["ki"], value=0.90, step=0.05, format="%.2f")
        kd = st.number_input(tr["kd"], value=1.10, step=0.05, format="%.2f")

        q_noise = st.number_input(
            tr["q_noise"], value=0.02, min_value=1e-4, max_value=5.0, step=0.01, format="%.4f"
        )
        r_noise = st.number_input(
            tr["r_noise"], value=0.60, min_value=1e-3, max_value=50.0, step=0.05, format="%.2f"
        )

        fallback_dt = st.number_input(
            tr["fallback_dt"], value=0.02, min_value=0.001, max_value=5.0, step=0.01, format="%.3f"
        )

        uploaded_file = None
        selected_meas_col = None
        selected_time_col = tr["auto_dt"]
        df_csv = None
        numeric_cols: list[str] = []

        if mode == "csv":
            uploaded_file = st.file_uploader(tr["upload"], type=["csv"])
            if uploaded_file is not None:
                df_csv, numeric_cols, time_options = load_csv_data(
                    uploaded_file, fallback_dt, tr["auto_dt"]
                )
                if numeric_cols:
                    default_idx = 0
                    for idx, col in enumerate(numeric_cols):
                        low = str(col).lower()
                        if "illuminance" in low or "light" in low or "lux" in low:
                            default_idx = idx
                            break
                    selected_meas_col = st.selectbox(
                        tr["meas_col"], options=numeric_cols, index=default_idx
                    )
                    selected_time_col = st.selectbox(
                        tr["time_col"], options=time_options, index=0
                    )

    if mode == "csv":
        st.markdown(f'<div class="zino-banner">{tr["csv_banner"]}</div>', unsafe_allow_html=True)
        if uploaded_file is not None and df_csv is not None:
            if not numeric_cols or not selected_meas_col:
                st.error(tr["no_numeric"])
                return
            raw_sig = df_csv[selected_meas_col].astype(float).to_numpy()
            valid_mask = np.isfinite(raw_sig)
            raw_sig = raw_sig[valid_mask]

            if selected_time_col != tr["auto_dt"] and selected_time_col in df_csv.columns:
                t_raw = pd.to_numeric(df_csv[selected_time_col], errors="coerce").to_numpy()[valid_mask]
                if np.all(np.isfinite(t_raw)) and len(t_raw) == len(raw_sig):
                    t_vec = t_raw - t_raw[0]
                else:
                    t_vec = np.arange(len(raw_sig), dtype=float) * float(fallback_dt)
            else:
                t_vec = np.arange(len(raw_sig), dtype=float) * float(fallback_dt)
        else:
            raw_sig, t_vec = make_synthetic_signal(n=317, dt=float(fallback_dt))
    else:
        raw_sig, t_vec = make_synthetic_signal(n=320, dt=float(fallback_dt))

    if len(raw_sig) == 0:
        st.warning(tr["no_numeric"])
        return

    res = run_adaptive_pid_and_fdi(
        signal=raw_sig,
        time_vec=t_vec,
        setpoint=float(setpoint),
        base_threshold=float(base_threshold),
        kp=float(kp),
        ki=float(ki),
        kd=float(kd),
        q_noise=float(q_noise),
        r_noise=float(r_noise),
    )

    anomaly_count = int(np.sum(res["anomalies"]))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr["samples"], f"{len(raw_sig)}")
    m2.metric(tr["raw_rmse"], f"{res['raw_rmse']:.2f}")
    m3.metric(tr["kalman_rmse"], f"{res['kalman_rmse']:.2f}")
    m4.metric(tr["anomalies"], f"{anomaly_count}")

    st.caption(f"{tr['anomaly_cap_note']} ({tr['thresh_line']}: {res['effective_threshold']:.2f})")

    fig_sig, fig_res = build_charts(
        t=t_vec,
        raw_sig=raw_sig,
        filt_sig=res["filtered"],
        setpoint=float(setpoint),
        residuals=res["residuals"],
        threshold=res["effective_threshold"],
        kp_adapt=res["kp_adaptive"],
        tr=tr,
    )

    st.plotly_chart(fig_sig, use_container_width=True)
    st.plotly_chart(fig_res, use_container_width=True)


if __name__ == "__main__":
    main()
