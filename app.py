import base64
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ==========================================
# 1. Unique Emblem & Page Configuration
# ==========================================
FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="16" fill="#5A1425"/>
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
  <path d="M17 22 L25 11 L30 23 L36 10 L41 23 L48 13 L44 26 Z" fill="#6B1D2F"/>
  <path d="M13 40 Q22 27 32 40 T51 35" fill="none" stroke="#8E243B" stroke-width="3.2" stroke-linecap="round"/>
  <polygon points="45,42 52,48 45,54 38,48" fill="#7A5600"/>
</svg>"""

st.set_page_config(
    page_title="ZINO Neuro-Adaptive Control & FDI",
    page_icon=FAVICON_URI,
    layout="wide",
)

# Color System:
# Deep Maroon Canvas: #5A1425 / #6B1D2F
# Very Light Green: #E8F8F0
# Very Dark Yellow: #7A5600
# Distinct Signature Maroon: #8E243B

st.markdown(
    """
<style>
    .stApp {
        background-color: #5A1425;
        color: #E8F8F0;
    }
    .stApp > header {
        background-color: #5A1425;
    }
    section[data-testid="stSidebar"] {
        background-color: #480F1D;
        border-right: 2px solid #7A5600;
    }
    section[data-testid="stSidebar"] * {
        color: #E8F8F0 !important;
    }
    .zino-header-card {
        background: linear-gradient(135deg, #6B1D2F 0%, #3E0C18 100%);
        border: 2px solid #7A5600;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 18px;
    }
    .zino-top {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 8px;
    }
    .zino-title {
        font-size: 24px;
        font-weight: 800;
        color: #E8F8F0;
        margin: 0;
        line-height: 1.25;
    }
    .zino-sub {
        font-size: 13px;
        color: #E8F8F0;
        opacity: 0.9;
        margin: 4px 0 12px 0;
    }
    .zino-author {
        display: inline-block;
        background-color: #E8F8F0;
        color: #8E243B;
        font-weight: 800;
        font-size: 13.5px;
        padding: 5px 14px;
        border-radius: 7px;
        border-left: 5px solid #7A5600;
    }
    .zino-mode-bar {
        background-color: #E8F8F0;
        color: #7A5600;
        border-left: 6px solid #7A5600;
        border-radius: 10px;
        padding: 11px 16px;
        font-weight: 700;
        font-size: 13.5px;
        margin-bottom: 16px;
    }
    div[data-testid="stMetric"] {
        background-color: #E8F8F0;
        border: 2px solid #7A5600;
        border-radius: 12px;
        padding: 14px 16px;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #5A1425 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        color: #7A5600 !important;
    }
    div[data-testid="stAlert"] {
        background-color: #E8F8F0;
        color: #5A1425;
        border: 2px solid #7A5600;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<div class="zino-header-card">
    <div class="zino-top">
        <div>{UNIQUE_EMBLEM_SVG}</div>
        <div class="zino-title">ZINO Neuro-Adaptive Control &amp; FDI Simulator</div>
    </div>
    <div class="zino-sub">Second-Order Plant • Discrete Kalman Filter • Fault Detection &amp; Isolation • CSV Replay</div>
    <div class="zino-author">Ismail Hasasna</div>
</div>
""",
    unsafe_allow_html=True,
)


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


def style_fig(fig, y1, y2):
    fig.update_layout(
        height=620,
        template="plotly_dark",
        paper_bgcolor="#480F1D",
        plot_bgcolor="#E8F8F0",
        font=dict(color="#E8F8F0"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            bgcolor="#5A1425",
            bordercolor="#7A5600",
            borderwidth=1.5,
            font=dict(color="#E8F8F0"),
        ),
        margin=dict(t=105, r=20, b=50, l=60),
    )
    fig.update_xaxes(
        title_text="Time (seconds)",
        gridcolor="rgba(107,29,47,0.18)",
        tickfont=dict(color="#5A1425"),
        title_font=dict(color="#E8F8F0"),
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text=y1,
        gridcolor="rgba(107,29,47,0.18)",
        tickfont=dict(color="#5A1425"),
        title_font=dict(color="#E8F8F0"),
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text=y2,
        gridcolor="rgba(122,86,0,0.22)",
        tickfont=dict(color="#7A5600"),
        title_font=dict(color="#E8F8F0"),
        row=2,
        col=1,
    )
    return fig


mode = st.sidebar.radio("Operating Mode", ["CSV Data Replay", "Synthetic Simulation"])
setpoint_val = st.sidebar.slider("Target Setpoint", 10.0, 120.0, 60.0, 5.0)
res_thresh = st.sidebar.slider("Residual Anomaly Threshold", 1.2, 6.0, 2.4, 0.2)
kp_init = st.sidebar.number_input("Base Kp", 0.5, 10.0, 2.2, 0.1)
ki_init = st.sidebar.number_input("Base Ki", 0.1, 5.0, 0.9, 0.1)
kd_init = st.sidebar.number_input("Base Kd", 0.1, 5.0, 1.1, 0.1)

if mode == "Synthetic Simulation":
    st.markdown(
        '<div class="zino-mode-bar">Synthetic Simulation — Computed automatically from simulation parameters below</div>',
        unsafe_allow_html=True,
    )
    sim_dur = st.sidebar.slider("Duration (s)", 10.0, 30.0, 20.0, 1.0)
    noise_std = st.sidebar.slider("Sensor Noise (σ)", 0.1, 5.0, 1.5, 0.1)
    fault_type = st.sidebar.selectbox(
        "Fault Scenario",
        [
            "Actuator Degradation (-65%)",
            "Load Shock (-25 N)",
            "Noise Burst + Actuator Loss",
            "Nominal (No Fault)",
        ],
    )
    fault_t = st.sidebar.slider("Fault Time (s)", 3.0, sim_dur - 3.0, 8.0, 0.5)

    dt = 0.02
    steps = max(int(sim_dur / dt), 10)
    t_arr = np.linspace(0.0, float(sim_dur), steps)

    p_std, p_zino = SecondOrderPlant(dt), SecondOrderPlant(dt)
    pid_std = AdaptivePIDController(dt, kp_init, ki_init, kd_init, adaptive=False)
    pid_zino = AdaptivePIDController(dt, kp_init, ki_init, kd_init, adaptive=True)
    kf = KalmanFilter1D(dt, process_var=0.05, measurement_var=max(noise_std**2, 1e-4))
    rng = np.random.default_rng(42)

    y_std_h, y_zino_h, z_h, kf_h, sev_h, kp_h = [], [], [], [], [], []
    sev = 0.0
    det_t = None

    for t in t_arr:
        load_d, n_mult, gain = 0.0, 1.0, 1.0
        if t >= fault_t and fault_type != "Nominal (No Fault)":
            if fault_type == "Actuator Degradation (-65%)":
                gain = 0.35
            elif fault_type == "Load Shock (-25 N)":
                load_d = -25.0
            elif fault_type == "Noise Burst + Actuator Loss":
                gain, n_mult = 0.45, 3.2

        p_std.actuator_gain = gain
        p_zino.actuator_gain = gain

        z_s = p_std.y + float(rng.normal(0.0, noise_std * n_mult))
        y_std_h.append(p_std.step(pid_std.compute(setpoint_val, z_s, 0.0), load_d))

        z_z = p_zino.y + float(rng.normal(0.0, noise_std * n_mult))
        y_est, dy_est, n_res = kf.step(z_z)
        if t > 2.0 and (abs(setpoint_val - y_est) > 4.5 or n_res > res_thresh):
            sev = min(1.0, sev + 0.04)
            if det_t is None and t >= fault_t:
                det_t = float(t)
        else:
            sev = max(0.0, sev - 0.01)

        y_zino_h.append(p_zino.step(pid_zino.compute(setpoint_val, y_est, dy_est, sev), load_d))
        z_h.append(z_z)
        kf_h.append(y_est)
        sev_h.append(sev * 100.0)
        kp_h.append(pid_zino.kp)

    mask = t_arr >= fault_t if np.any(t_arr >= fault_t) else np.ones_like(t_arr, dtype=bool)
    rmse_s = float(np.sqrt(np.mean((setpoint_val - np.array(y_std_h)[mask]) ** 2)))
    rmse_z = float(np.sqrt(np.mean((setpoint_val - np.array(y_zino_h)[mask]) ** 2)))
    imp = max(0.0, ((rmse_s - rmse_z) / max(rmse_s, 1e-6)) * 100.0)
    sup = max(0.0, (1.0 - np.std(np.array(kf_h) - np.array(y_zino_h)) / max(np.std(np.array(z_h) - np.array(y_zino_h)), 1e-6)) * 100.0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fixed PID RMSE", f"{rmse_s:.2f}")
    c2.metric("ZINO Adaptive RMSE", f"{rmse_z:.2f}", delta=f"-{imp:.1f}% Error")
    c3.metric("Kalman Suppression", f"{sup:.1f}%")
    c4.metric("FDI Latency", f"{max(0.0, det_t - fault_t):.2f} s" if det_t is not None else "None")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12)
    fig.add_trace(go.Scatter(x=t_arr, y=np.full_like(t_arr, setpoint_val), name="Setpoint", line=dict(color="#6B1D2F", dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=z_h, name="Noisy Sensor", mode="markers", marker=dict(size=3.5, color="rgba(122,86,0,0.5)")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=y_std_h, name="Fixed PID", line=dict(color="#8E243B", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=y_zino_h, name="ZINO Adaptive", line=dict(color="#1B7F5C", width=3)), row=1, col=1)
    if fault_type != "Nominal (No Fault)":
        fig.add_vline(x=fault_t, line_width=2, line_dash="dot", line_color="#7A5600", row=1, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=sev_h, name="Fault Severity (%)", fill="tozeroy", line=dict(color="#7A5600")), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_arr, y=kp_h, name="Adaptive Kp(t)", line=dict(color="#6B1D2F", width=2.4)), row=2, col=1)
    st.plotly_chart(style_fig(fig, "Physical State", "Severity (%) / Gain"), use_container_width=True)

else:
    st.markdown(
        '<div class="zino-mode-bar">CSV Data Replay — Upload a sensor CSV log or download the sample log to inspect real/logged series</div>',
        unsafe_allow_html=True,
    )
    up = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    fb_dt = st.sidebar.number_input("Fallback dt (s)", 0.005, 1.0, 0.02, 0.005)
    sample = sample_csv_df()
    st.sidebar.download_button("Download Sample CSV", sample.to_csv(index=False).encode("utf-8"), "zino_sample.csv", "text/csv")

    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            st.stop()
    else:
        df = sample

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        st.error("CSV has no numeric columns.")
        st.stop()

    m_col = st.sidebar.selectbox("Measurement Column", num_cols, index=num_cols.index("measurement") if "measurement" in num_cols else 0)
    t_col = st.sidebar.selectbox("Time Column", ["Auto-generate from dt"] + [c for c in num_cols if c != m_col], index=0)

    mask = df[m_col].notna()
    z_s = df.loc[mask, m_col].to_numpy(dtype=float)
    if len(z_s) < 5:
        st.error("Need at least 5 numeric points.")
        st.stop()

    if t_col != "Auto-generate from dt":
        t_s = df.loc[mask, t_col].to_numpy(dtype=float)
        diffs = np.diff(t_s)
        dt = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else float(fb_dt)
    else:
        dt = float(fb_dt)
        t_s = np.arange(len(z_s), dtype=float) * dt

    d_s = np.diff(z_s)
    r_var = max(float(np.var(d_s) / 2.0), 1e-4) if len(d_s) > 0 else 1.0
    kf = KalmanFilter1D(dt, process_var=0.05, measurement_var=r_var, initial_state=float(z_s[0]))
    pid_z = AdaptivePIDController(dt, kp_init, ki_init, kd_init, adaptive=True)

    kf_h, res_h, kp_h = [], [], []
    sev, anom = 0.0, 0
    for zv in z_s:
        ye, dye, nr = kf.step(float(zv))
        if nr > res_thresh:
            anom += 1
            sev = min(1.0, sev + 0.08)
        else:
            sev = max(0.0, sev - 0.02)
        _ = pid_z.compute(setpoint_val, ye, dye, sev)
        kf_h.append(ye)
        res_h.append(nr)
        kp_h.append(pid_z.kp)

    kf_arr = np.array(kf_h, dtype=float)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples", int(len(z_s)))
    c2.metric("Raw RMSE", f"{np.sqrt(np.mean((z_s - setpoint_val) ** 2)):.2f}")
    c3.metric("Kalman RMSE", f"{np.sqrt(np.mean((kf_arr - setpoint_val) ** 2)):.2f}")
    c4.metric("Anomalies", int(anom))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12)
    fig.add_trace(go.Scatter(x=t_s, y=z_s, name="Raw CSV", mode="lines+markers", marker=dict(size=3, color="rgba(122,86,0,0.55)"), line=dict(color="#7A5600", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_s, y=kf_arr, name="Kalman Estimate", line=dict(color="#1B7F5C", width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_s, y=np.full_like(t_s, setpoint_val), name="Setpoint", line=dict(color="#6B1D2F", dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=t_s, y=res_h, name="Residual", line=dict(color="#7A5600", width=2.2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_s, y=np.full_like(t_s, res_thresh), name="Threshold", line=dict(color="#8E243B", dash="dot")), row=2, col=1)
    fig.add_trace(go.Scatter(x=t_s, y=kp_h, name="Adaptive Kp(t)", line=dict(color="#6B1D2F", width=2.4)), row=2, col=1)
    st.plotly_chart(style_fig(fig, "Signal / State", "Residual / Gain"), use_container_width=True)
