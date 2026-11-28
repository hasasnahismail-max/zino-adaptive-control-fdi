import base64
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ==========================================
# 1. Unique Vector Emblem & Page Config
# ==========================================
UNIQUE_FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect width="64" height="64" rx="16" fill="#6B1D2F"/>
  <path d="M16 20 L24 11 L29 21 L36 10 L41 21 L49 13 L45 25 Z" fill="#7A5600"/>
  <path d="M12 38 Q22 25 32 38 T52 34" fill="none" stroke="#E8F8F0" stroke-width="4" stroke-linecap="round"/>
  <circle cx="46" cy="46" r="7" fill="none" stroke="#E8F8F0" stroke-width="3"/>
  <circle cx="46" cy="46" r="2.5" fill="#7A5600"/>
</svg>"""

FAVICON_DATA_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(UNIQUE_FAVICON_SVG.encode("utf-8")).decode("utf-8")
)

UNIQUE_BADGE_SVG = """<svg width="56" height="56" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
  <polygon points="32,3 58,18 58,46 32,61 6,46 6,18" fill="#E8F8F0" stroke="#7A5600" stroke-width="2.5"/>
  <path d="M18 22 L25 12 L30 23 L36 11 L41 23 L47 14 L44 26 Z" fill="#6B1D2F"/>
  <path d="M14 39 Q23 27 32 39 T50 35" fill="none" stroke="#8E243B" stroke-width="3.2" stroke-linecap="round"/>
  <circle cx="44" cy="47" r="6.5" fill="none" stroke="#7A5600" stroke-width="2.6"/>
  <line x1="48.8" y1="51.8" x2="53.5" y2="56.5" stroke="#7A5600" stroke-width="2.8" stroke-linecap="round"/>
</svg>"""

st.set_page_config(
    page_title="ZINO Neuro-Adaptive Control & FDI",
    page_icon=FAVICON_DATA_URI,
    layout="wide",
)

# Palette:
# Primary UI Maroon: #6B1D2F | Soft Light Surface: #F6FBF8 & #E8F8F0
# Very Dark Yellow: #7A5600 | Distinct Signature Maroon: #8E243B

st.markdown(
    """
<style>
    .stApp {
        background-color: #F6FBF8;
        color: #1F2421;
    }
    section[data-testid="stSidebar"] {
        background-color: #EFE8EA;
        border-right: 2px solid #6B1D2F;
    }
    .zino-banner {
        background: linear-gradient(135deg, #6B1D2F 0%, #4A1220 100%);
        color: #E8F8F0;
        padding: 20px 24px;
        border-radius: 12px;
        border-bottom: 5px solid #7A5600;
        margin-bottom: 18px;
    }
    .zino-top-row {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 8px;
    }
    .zino-title {
        font-size: 25px;
        font-weight: 800;
        color: #E8F8F0;
        margin: 0;
        line-height: 1.25;
    }
    .zino-subtitle {
        font-size: 13.5px;
        color: #E8F8F0;
        opacity: 0.92;
        margin: 4px 0 10px 0;
    }
    .zino-credit {
        display: inline-block;
        background-color: #E8F8F0;
        color: #8E243B;
        font-weight: 700;
        font-size: 13px;
        padding: 5px 12px;
        border-radius: 6px;
        border-left: 4px solid #7A5600;
    }
    .zino-section-note {
        background-color: #E8F8F0;
        color: #7A5600;
        border: 1px solid #C8E6D5;
        border-left: 5px solid #7A5600;
        padding: 10px 14px;
        border-radius: 8px;
        font-size: 13.5px;
        font-weight: 600;
        margin-bottom: 14px;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
<div class="zino-banner">
    <div class="zino-top-row">
        <div>{UNIQUE_BADGE_SVG}</div>
        <div class="zino-title">ZINO Neuro-Adaptive Control &amp; Fault-Tolerant Simulator</div>
    </div>
    <div class="zino-subtitle">
        Second-Order Plant Modeling • Discrete Kalman State Estimation • Residual-Based Fault Detection &amp; Isolation • CSV Replay
    </div>
    <div class="zino-credit">تصميم اسماعيل حساسنة Ismail Hasasna</div>
</div>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 2. Mathematical & Control Core Classes
# ==========================================
class KalmanFilter1D:
    """Discrete Kalman Filter for noisy sensor state estimation & residual generation."""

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
        self.P = np.eye(2, dtype=float) * 1.0

    def step(self, z):
        z_val = float(z)
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        y = np.array([[z_val]], dtype=float) - (self.H @ x_pred)
        S = self.H @ P_pred @ self.H.T + self.R
        s_scalar = max(float(S[0, 0]), 1e-9)
        K = (P_pred @ self.H.T) / s_scalar

        self.x = x_pred + K @ y
        self.P = (np.eye(2, dtype=float) - K @ self.H) @ P_pred

        normalized_residual = float(abs(y[0, 0]) / np.sqrt(s_scalar))
        return float(self.x[0, 0]), float(self.x[1, 0]), normalized_residual


class SecondOrderPlant:
    """Physical Second-Order Dynamic System: m*y'' + c*y' + k*y = gain * u + disturbance"""

    def __init__(self, dt, mass=1.2, damping=0.8, stiffness=0.5, actuator_gain=1.0):
        self.dt = max(float(dt), 1e-4)
        self.mass = max(float(mass), 1e-3)
        self.damping = float(damping)
        self.stiffness = float(stiffness)
        self.actuator_gain = float(actuator_gain)
        self.y = 0.0
        self.dy = 0.0

    def step(self, u, load_disturbance=0.0):
        u_clamped = float(np.clip(u, -50.0, 50.0))
        ddy = (
            self.actuator_gain * u_clamped
            + float(load_disturbance)
            - self.damping * self.dy
            - self.stiffness * self.y
        ) / self.mass
        self.dy += ddy * self.dt
        self.y += self.dy * self.dt
        return float(self.y)


class AdaptivePIDController:
    """PID Controller with Residual/Severity-Triggered Gain Adaptation."""

    def __init__(self, dt, kp, ki, kd, adaptive=True):
        self.dt = max(float(dt), 1e-4)
        self.kp_base = float(kp)
        self.ki_base = float(ki)
        self.kd_base = float(kd)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.adaptive = bool(adaptive)
        self.integral = 0.0
        self.prev_error = 0.0
        self.adaptation_factor = 1.0

    def compute(self, setpoint, measured_state, state_rate, fault_severity=0.0):
        error = float(setpoint) - float(measured_state)
        sev = float(np.clip(fault_severity, 0.0, 1.0))

        if self.adaptive:
            target_boost = 1.0 + 1.45 * sev + 0.15 * np.tanh(abs(error) / 10.0)
            self.adaptation_factor += 0.08 * (target_boost - self.adaptation_factor)
            self.kp = self.kp_base * self.adaptation_factor
            self.ki = self.ki_base * (1.0 + 1.8 * sev)
            self.kd = self.kd_base * np.sqrt(max(self.adaptation_factor, 1e-4))
        else:
            self.kp = self.kp_base
            self.ki = self.ki_base
            self.kd = self.kd_base

        self.integral = float(np.clip(self.integral + error * self.dt, -30.0, 30.0))
        derivative = (
            -float(state_rate)
            if self.adaptive
            else (error - self.prev_error) / self.dt
        )
        self.prev_error = error

        return float(
            self.kp * error + self.ki * self.integral + self.kd * derivative
        )


def generate_sample_replay_df(dt=0.02, duration=20.0):
    """Generates realistic sensor log data with measurement noise, step jump, and spike."""
    steps = max(int(duration / max(dt, 1e-4)), 20)
    t = np.linspace(0.0, float(duration), steps)
    rng = np.random.default_rng(101)
    baseline = 55.0 * (1.0 - np.exp(-t / 1.8))
    noise = rng.normal(0.0, 1.4, size=steps)
    step_jump = np.where(t >= 9.0, -14.0, 0.0)
    spike = np.zeros(steps)
    spike_idx = int(13.5 / max(dt, 1e-4))
    if 0 <= spike_idx < steps:
        spike[spike_idx : min(steps, spike_idx + 4)] = 22.0
    measurement = baseline + noise + step_jump + spike
    return pd.DataFrame({"time": np.round(t, 4), "measurement": np.round(measurement, 4)})


def apply_chart_theme(fig, y1_title, y2_title):
    fig.update_layout(
        height=640,
        template="plotly_white",
        paper_bgcolor="#F6FBF8",
        plot_bgcolor="#E8F8F0",
        font=dict(color="#1F2421"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(232, 248, 240, 0.92)",
            bordercolor="#7A5600",
            borderwidth=1,
        ),
        margin=dict(t=110, r=25, b=55, l=65),
    )
    fig.update_xaxes(
        title_text="Time (seconds)",
        gridcolor="rgba(107, 29, 47, 0.14)",
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text=y1_title,
        gridcolor="rgba(107, 29, 47, 0.14)",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text=y2_title,
        gridcolor="rgba(122, 86, 0, 0.18)",
        row=2,
        col=1,
    )
    return fig


# ==========================================
# 3. Sidebar Controls
# ==========================================
st.sidebar.markdown("### ZINO Control & Replay Panel")
data_mode = st.sidebar.radio(
    "Operating Mode",
    ["Synthetic Simulation", "CSV Data Replay"],
)

setpoint_val = st.sidebar.slider("Target Setpoint", 10.0, 120.0, 60.0, 5.0)
residual_threshold = st.sidebar.slider(
    "Residual Anomaly Threshold", 1.2, 6.0, 2.4, 0.2
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Base Controller Gains")
kp_init = st.sidebar.number_input("Base Kp", 0.5, 10.0, 2.2, 0.1)
ki_init = st.sidebar.number_input("Base Ki", 0.1, 5.0, 0.9, 0.1)
kd_init = st.sidebar.number_input("Base Kd", 0.1, 5.0, 1.1, 0.1)


# ==========================================
# 4. Execution: Synthetic vs. CSV Replay
# ==========================================
if data_mode == "Synthetic Simulation":
    st.markdown(
        '<div class="zino-section-note">Active Mode: Synthetic Physical Simulation — Testing Kalman filtering, fault detection latency, and adaptive gain scheduling under injected faults.</div>',
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Fault Injection Scenario")
    sim_duration = st.sidebar.slider("Simulation Duration (s)", 10.0, 30.0, 20.0, 1.0)
    sensor_noise_std = st.sidebar.slider("Sensor Noise StdDev (σ)", 0.1, 5.0, 1.5, 0.1)
    fault_type = st.sidebar.selectbox(
        "Injected Physical Fault",
        [
            "Actuator Degradation (-65% Efficiency)",
            "Sudden External Load Shock (+25 N)",
            "Sensor Noise Burst + Actuator Loss",
            "No Fault (Nominal Operation)",
        ],
    )
    fault_time = st.sidebar.slider(
        "Fault Injection Time (s)", 3.0, sim_duration - 3.0, 8.0, 0.5
    )

    dt = 0.02
    steps = max(int(sim_duration / dt), 10)
    time_arr = np.linspace(0.0, float(sim_duration), steps)

    plant_std = SecondOrderPlant(dt)
    plant_zino = SecondOrderPlant(dt)
    pid_std = AdaptivePIDController(dt, kp_init, ki_init, kd_init, adaptive=False)
    pid_zino = AdaptivePIDController(dt, kp_init, ki_init, kd_init, adaptive=True)
    kf = KalmanFilter1D(
        dt, process_var=0.05, measurement_var=max(sensor_noise_std**2, 1e-4)
    )

    rng = np.random.default_rng(42)
    y_std_hist, y_zino_hist, y_noisy_hist, y_kf_hist = [], [], [], []
    fault_score_hist, kp_hist = [], []
    fault_severity_est = 0.0
    fault_detected_time = None

    for t in time_arr:
        load_dist = 0.0
        noise_mult = 1.0
        act_gain = 1.0

        if t >= fault_time and fault_type != "No Fault (Nominal Operation)":
            if fault_type == "Actuator Degradation (-65% Efficiency)":
                act_gain = 0.35
            elif fault_type == "Sudden External Load Shock (+25 N)":
                load_dist = -25.0
            elif fault_type == "Sensor Noise Burst + Actuator Loss":
                act_gain = 0.45
                noise_mult = 3.2

        plant_std.actuator_gain = act_gain
        plant_zino.actuator_gain = act_gain

        z_std = plant_std.y + float(rng.normal(0.0, sensor_noise_std * noise_mult))
        u_std = pid_std.compute(setpoint_val, z_std, 0.0)
        y_std = plant_std.step(u_std, load_dist)

        z_zino = plant_zino.y + float(rng.normal(0.0, sensor_noise_std * noise_mult))
        y_est, dy_est, norm_res = kf.step(z_zino)

        tracking_err = abs(setpoint_val - y_est)
        if t > 2.0 and (tracking_err > 4.5 or norm_res > residual_threshold):
            fault_severity_est = min(1.0, fault_severity_est + 0.04)
            if fault_detected_time is None and t >= fault_time:
                fault_detected_time = float(t)
        else:
            fault_severity_est = max(0.0, fault_severity_est - 0.01)

        u_zino = pid_zino.compute(setpoint_val, y_est, dy_est, fault_severity_est)
        y_zino = plant_zino.step(u_zino, load_dist)

        y_std_hist.append(y_std)
        y_zino_hist.append(y_zino)
        y_noisy_hist.append(z_zino)
        y_kf_hist.append(y_est)
        fault_score_hist.append(fault_severity_est * 100.0)
        kp_hist.append(pid_zino.kp)

    post_fault_mask = time_arr >= fault_time
    if not np.any(post_fault_mask):
        post_fault_mask = np.ones_like(time_arr, dtype=bool)

    rmse_std = float(
        np.sqrt(np.mean((setpoint_val - np.array(y_std_hist)[post_fault_mask]) ** 2))
    )
    rmse_zino = float(
        np.sqrt(np.mean((setpoint_val - np.array(y_zino_hist)[post_fault_mask]) ** 2))
    )
    improvement_pct = max(0.0, ((rmse_std - rmse_zino) / max(rmse_std, 1e-6)) * 100.0)
    noise_reduction = max(
        0.0,
        (
            1.0
            - np.std(np.array(y_kf_hist) - np.array(y_zino_hist))
            / max(np.std(np.array(y_noisy_hist) - np.array(y_zino_hist)), 1e-6)
        )
        * 100.0,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Standard PID Post-Fault RMSE",
        f"{rmse_std:.2f}",
        delta="Fixed Gains",
        delta_color="inverse",
    )
    col2.metric(
        "ZINO Adaptive Post-Fault RMSE",
        f"{rmse_zino:.2f}",
        delta=f"-{improvement_pct:.1f}% Error",
    )
    col3.metric(
        "Kalman Noise Suppression",
        f"{noise_reduction:.1f}%",
        delta="State Filter",
    )
    col4.metric(
        "FDI Detection Latency",
        f"{max(0.0, fault_detected_time - fault_time):.2f} s"
        if fault_detected_time is not None
        else "No Fault Flag",
        delta="Residual Monitor",
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "System State Response: ZINO Adaptive + Kalman vs. Fixed PID",
            "Estimated Fault Severity (%) & Adaptive Gain Kp(t)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=time_arr,
            y=np.full_like(time_arr, setpoint_val),
            name="Setpoint",
            line=dict(color="#6B1D2F", width=2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_arr,
            y=y_noisy_hist,
            name="Noisy Sensor",
            mode="markers",
            marker=dict(size=3.5, color="rgba(122, 86, 0, 0.45)"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_arr,
            y=y_std_hist,
            name="Fixed PID",
            line=dict(color="#8E243B", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_arr,
            y=y_zino_hist,
            name="ZINO Adaptive",
            line=dict(color="#1B7F5C", width=3),
        ),
        row=1,
        col=1,
    )

    if fault_type != "No Fault (Nominal Operation)":
        fig.add_vline(
            x=fault_time,
            line_width=2,
            line_dash="dot",
            line_color="#7A5600",
            annotation_text="Fault Injected",
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=time_arr,
            y=fault_score_hist,
            name="Fault Severity (%)",
            fill="tozeroy",
            line=dict(color="#7A5600", width=2),
            fillcolor="rgba(122, 86, 0, 0.25)",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_arr,
            y=kp_hist,
            name="Adaptive Kp(t)",
            line=dict(color="#6B1D2F", width=2.2),
        ),
        row=2,
        col=1,
    )

    fig = apply_chart_theme(fig, "Physical State", "Severity (%) / Gain")
    st.plotly_chart(fig, use_container_width=True)

else:
    st.markdown(
        '<div class="zino-section-note">Active Mode: CSV Data Replay — Replaying real or logged sensor measurements through the Discrete Kalman Filter and Residual Anomaly Detector.</div>',
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### CSV Replay Input")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Sensor Log (CSV)", type=["csv"]
    )
    fallback_dt = st.sidebar.number_input(
        "Fallback dt if Time Missing (s)", 0.005, 1.0, 0.02, 0.005
    )

    sample_df = generate_sample_replay_df(dt=0.02, duration=20.0)
    st.sidebar.download_button(
        label="Download Sample CSV",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="zino_sensor_sample_log.csv",
        mime="text/csv",
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            st.stop()
    else:
        st.info(
            "Using built-in sample log (includes sensor noise, a step jump at 9.0s, and a spike at 13.5s). Upload any CSV or download the sample above to test externally."
        )
        df = generate_sample_replay_df(dt=fallback_dt, duration=20.0)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        st.error("The selected CSV does not contain numeric columns.")
        st.stop()

    default_meas_idx = (
        numeric_cols.index("measurement") if "measurement" in numeric_cols else 0
    )
    meas_col = st.sidebar.selectbox(
        "Sensor Measurement Column", numeric_cols, index=default_meas_idx
    )
    time_col_options = ["Auto-generate from dt"] + [
        c for c in numeric_cols if c != meas_col
    ]
    time_col = st.sidebar.selectbox("Time Column", time_col_options, index=0)

    valid_mask = df[meas_col].notna()
    z_series = df.loc[valid_mask, meas_col].to_numpy(dtype=float)
    if len(z_series) < 5:
        st.error("At least 5 valid numeric rows are required for replay.")
        st.stop()

    if time_col != "Auto-generate from dt":
        t_series = df.loc[valid_mask, time_col].to_numpy(dtype=float)
        dt_diffs = np.diff(t_series)
        pos_diffs = dt_diffs[dt_diffs > 0]
        dt = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else float(fallback_dt)
    else:
        dt = float(fallback_dt)
        t_series = np.arange(len(z_series), dtype=float) * dt

    diff_series = np.diff(z_series)
    est_noise_var = (
        max(float(np.var(diff_series) / 2.0), 1e-4) if len(diff_series) > 0 else 1.0
    )

    kf = KalmanFilter1D(
        dt,
        process_var=0.05,
        measurement_var=est_noise_var,
        initial_state=float(z_series[0]),
    )
    pid_zino = AdaptivePIDController(dt, kp_init, ki_init, kd_init, ad
