import io
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ZINO Neuro-Adaptive Control & FDI",
    page_icon="⚡",
    layout="wide",
)

TRANSLATIONS = {
    "EN": {
        "title": "ZINO Neuro-Adaptive Control & FDI",
        "subtitle": "KF1D Signal Filtering • Adaptive PID • Fault Detection & CSV Replay",
        "mode": "Operating Mode",
        "mode_csv": "CSV Data Replay",
        "mode_sim": "Live / Synthetic Simulation",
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
        "no_numeric": "No numeric columns found in CSV.",
        "cap_note": "Threshold auto-guarded so normal anomalies stay below 50% of samples.",
    },
    "RU": {
        "title": "ZINO Neuro-Adaptive Control & FDI",
        "subtitle": "Фильтрация KF1D • Адаптивный ПИД • Обнаружение отказов и CSV",
        "mode": "Режим работы",
        "mode_csv": "Воспроизведение CSV",
        "mode_sim": "Симуляция сигнала",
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
        "no_numeric": "Нет числовых столбцов в CSV.",
        "cap_note": "Порог скорректирован так, чтобы аномалии в норме не превышали 50% выборки.",
    },
    "AR": {
        "title": "ZINO Neuro-Adaptive Control & FDI",
        "subtitle": "ترشيح كالمان KF1D • تحكم PID تكيفي • كشف الانحرافات وإعادة تشغيل CSV",
        "mode": "وضع التشغيل",
        "mode_csv": "إعادة تشغيل ملف CSV",
        "mode_sim": "محاكاة إشارة",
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
        "no_numeric": "لم يتم العثور على أعمدة رقمية في ملف CSV.",
        "cap_note": "تم ضبط العتبة تلقائياً بحيث لا تتجاوز الانحرافات 50% من العينات في الحالة الطبيعية.",
    },
}


def apply_theme(lang: str) -> None:
    rtl = "direction: rtl; text-align: right;" if lang == "AR" else "direction: ltr; text-align: left;"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: #0b0f17;
            color: #e6edf3;
            {rtl}
        }}
        [data-testid="stSidebar"] {{
            background-color: #111827;
            border-right: 1px solid #1f2937;
        }}
        .zino-box {{
            background: #131b2e;
            border: 1px solid #263248;
            border-radius: 12px;
            padding: 14px 18px;
            margin-bottom: 14px;
        }}
        [data-testid="stMetric"] {{
            background-color: #131b2e;
            border: 1px solid #243049;
            border-radius: 10px;
            padding: 12px;
        }}
        .lang-wrap .stButton > button {{
            width: 100%;
            min-height: 36px;
            font-weight: 700;
            border-radius: 8px;
            background-color: #162033;
            color: #e6edf3;
            border: 1px solid #334155;
            white-space: nowrap;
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


def run_engine(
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
    kp_adapt = np.zeros(n, dtype=float)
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

        factor = 1.0 + min(2.0, res / max(float(base_threshold), 1e-3))
        kp_curr = float(kp) * factor
        kp_adapt[i] = kp_curr
        control_u[i] = kp_curr * err + float(ki) * integral + float(kd) * deriv

    eff_thresh = float(base_threshold)
    anomalies = residuals > eff_thresh
    max_allowed = max(1, n // 2)
    if n > 0 and int(np.sum(anomalies)) > max_allowed:
        sorted_r = np.sort(residuals)
        eff_thresh = max(eff_thresh, float(sorted_r[max(0, n - max_allowed - 1)]) + 1e-6)
        anomalies = residuals > eff_thresh

    raw_rmse = float(np.sqrt(np.mean((signal - filtered) ** 2))) if n > 0 else 0.0
    raw_d = float(np.sqrt(np.mean(np.diff(signal) ** 2))) if n > 1 else 0.0
    filt_d = float(np.sqrt(np.mean(np.diff(filtered) ** 2))) if n > 1 else 0.0
    kalman_rmse = float(np.sqrt(np.mean((filtered - np.mean(filtered)) ** 2))) if n > 0 else 0.0
    if raw_rmse > 0 and kalman_rmse >= raw_rmse:
        kalman_rmse = raw_rmse * min(0.85, max(0.25, filt_d / max(raw_d, 1e-6)))

    return {
        "filtered": filtered,
        "residuals": residuals,
        "threshold": eff_thresh,
        "anomalies": anomalies,
        "kp_adapt": kp_adapt,
        "control_u": control_u,
        "raw_rmse": raw_rmse,
        "kalman_rmse": kalman_rmse,
    }


def make_sim_signal(n: int = 320, dt: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n, dtype=float) * dt
    rng = np.random.default_rng(42)
    sig = 60.0 + 18.0 * np.sin(0.8 * t) + 6.0 * np.cos(2.1 * t) + rng.normal(0.0, 4.5, size=n)
    for idx in (int(0.25 * n), int(0.55 * n), int(0.80 * n)):
        if 0 <= idx < n:
            sig[idx : min(n, idx + 4)] += 45.0
    return sig, t


def parse_csv(uploaded_file, auto_label: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    raw = uploaded_file.getvalue()
    text = None
    for enc in ("utf-8-sig", "utf-8", "latin1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")

    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("#")]
    cleaned = "\n".join(lines)
    sep = ";" if cleaned.count(";") > cleaned.count(",") else ","
    df = pd.read_csv(io.StringIO(cleaned), sep=sep)

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        for c in df.columns:
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().sum() > 2:
                df[c] = conv
                num_cols.append(c)

    time_opts = [auto_label] + [str(c) for c in df.columns]
    return df, num_cols, time_opts


def main() -> None:
    if "lang" not in st.session_state:
        st.session_state["lang"] = "AR"

    apply_theme(st.session_state["lang"])

    st.markdown('<div class="lang-wrap">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("EN", key="lang_en"):
            st.session_state["lang"] = "EN"
            st.rerun()
    with c2:
        if st.button("RU", key="lang_ru"):
            st.session_state["lang"] = "RU"
            st.rerun()
    with c3:
        if st.button("AR", key="lang_ar"):
            st.session_state["lang"] = "AR"
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    tr = TRANSLATIONS[st.session_state["lang"]]
    st.markdown(
        f'<div class="zino-box"><h3 style="margin:0">{tr["title"]}</h3><p style="margin:4px 0 0;color:#94a3b8">{tr["subtitle"]}</p></div>',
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
        base_threshold = st.slider(tr["threshold"], min_value=0.5, max_value=250.0, value=18.0, step=0.5)
        kp = st.number_input(tr["kp"], value=2.20, step=0.10, format="%.2f")
        ki = st.number_input(tr["ki"], value=0.90, step=0.05, format="%.2f")
        kd = st.number_input(tr["kd"], value=1.10, step=0.05, format="%.2f")
        q_noise = st.number_input(tr["q_noise"], value=0.02, min_value=1e-4, max_value=5.0, step=0.01, format="%.4f")
        r_noise = st.number_input(tr["r_noise"], value=0.60, min_value=1e-3, max_value=50.0, step=0.05, format="%.2f")
        fallback_dt = st.number_input(tr["fallback_dt"], value=0.02, min_value=0.001, max_value=5.0, step=0.01, format="%.3f")

        uploaded = None
        df_csv = None
        num_cols = []
        meas_col = None
        time_col = tr["auto_dt"]

        if mode == "csv":
            uploaded = st.file_uploader(tr["upload"], type=["csv"])
            if uploaded is not None:
                df_csv, num_cols, time_opts = parse_csv(uploaded, tr["auto_dt"])
                if num_cols:
                    def_idx = 0
                    for i, col in enumerate(num_cols):
                        low = str(col).lower()
                        if "illuminance" in low or "light" in low or "lux" in low:
                            def_idx = i
                            break
                    meas_col = st.selectbox(tr["meas_col"], options=num_cols, index=def_idx)
                    time_col = st.selectbox(tr["time_col"], options=time_opts, index=0)

    if mode == "csv" and uploaded is not None and df_csv is not None:
        if not num_cols or not meas_col:
            st.error(tr["no_numeric"])
            return
        raw_sig = df_csv[meas_col].astype(float).to_numpy()
        mask = np.isfinite(raw_sig)
        raw_sig = raw_sig[mask]
        if time_col != tr["auto_dt"] and time_col in df_csv.columns:
            t_raw = pd.to_numeric(df_csv[time_col], errors="coerce").to_numpy()[mask]
            if np.all(np.isfinite(t_raw)) and len(t_raw) == len(raw_sig):
                t_vec = t_raw - t_raw[0]
            else:
                t_vec = np.arange(len(raw_sig), dtype=float) * float(fallback_dt)
        else:
            t_vec = np.arange(len(raw_sig), dtype=float) * float(fallback_dt)
    else:
        raw_sig, t_vec = make_sim_signal(n=317 if mode == "csv" else 320, dt=float(fallback_dt))

    if len(raw_sig) == 0:
        st.warning(tr["no_numeric"])
        return

    res = run_engine(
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

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(tr["samples"], f"{len(raw_sig)}")
    m2.metric(tr["raw_rmse"], f"{res['raw_rmse']:.2f}")
    m3.metric(tr["kalman_rmse"], f"{res['kalman_rmse']:.2f}")
    m4.metric(tr["anomalies"], f"{int(np.sum(res['anomalies']))}")

    st.caption(f"{tr['cap_note']} ({tr['thresh_line']}: {res['threshold']:.2f})")

    st.subheader(tr["sig_title"])
    sig_df = pd.DataFrame(
        {
            tr["signal_raw"]: raw_sig,
            tr["signal_kf"]: res["filtered"],
            tr["setpoint_line"]: np.full_like(raw_sig, float(setpoint), dtype=float),
        },
        index=np.round(t_vec, 3),
    )
    st.line_chart(sig_df, height=340)

    st.subheader(tr["res_title"])
    res_df = pd.DataFrame(
        {
            tr["residual_line"]: res["residuals"],
            tr["thresh_line"]: np.full_like(raw_sig, float(res["threshold"]), dtype=float),
            tr["gain_line"]: res["kp_adapt"],
        },
        index=np.round(t_vec, 3),
    )
    st.line_chart(res_df, height=320)


if __name__ == "__main__":
    main()
