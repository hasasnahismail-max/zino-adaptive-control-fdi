import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. Page Configuration & Branding
# ==========================================
st.set_page_config(
    page_title="ZINO Adaptive Control & FDI Engine",
    page_icon="⚙️",
    layout="wide"
)

st.markdown("""
<style>
    .main-header {font-size: 26px; font-weight: 700; color: #00D4AA; margin-bottom: 0px;}
    .sub-header {font-size: 14px; color: #A0AAB2; margin-top: 2px; margin-bottom: 20px;}
    .metric-box {background-color: #161B22; padding: 15px; border-radius: 8px; border-left: 4px solid #00D4AA;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">ZINO Neuro-Adaptive Control & Fault-Tolerant Simulator</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">State-Space Physical Modeling • Kalman State Estimation • Residual-Based Fault Detection & Adaptive PID • Developer: Ismail Hasasna</div>', unsafe_allow_html=True)

# ==========================================
# 2. Mathematical & Control Core Classes
# ==========================================
class KalmanFilter1D:
    """Discrete Kalman Filter for noisy sensor state estimation & residual generation."""
    def __init__(self, dt, process_var, measurement_var, initial_state=0.0):
        self.dt = dt
        # State vector: [position/output, velocity/rate]
        self.x = np.array([[initial_state], [0.0]])
        self.F = np.array([[1.0, dt], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.Q = process_var * np.array([[0.25 * dt**4, 0.5 * dt**3],
                                         [0.5 * dt**3, dt**2]])
        self.R = np.array([[measurement_var]])
        self.P = np.eye(2) * 1.0

    def step(self, z):
        # Predict
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # Innovation / Residual (used for Fault Detection)
        y = np.array([[z]]) - (self.H @ x_pred)
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        # Update
        self.x = x_pred + K @ y
        self.P = (np.eye(2) - K @ self.H) @ P_pred

        normalized_residual = float(np.abs(y[0, 0]) / np.sqrt(S[0, 0]))
        return float(self.x[0, 0]), float(self.x[1, 0]), normalized_residual


class SecondOrderPlant:
    """Physical Second-Order Dynamic System: m*y'' + c*y' + k*y = gain * u + disturbance"""
    def __init__(self, dt, mass=1.2, damping=0.8, stiffness=0.5, actuator_gain=1.0):
        self.dt = dt
        self.mass = mass
        self.damping = damping
        self.stiffness = stiffness
        self.actuator_gain = actuator_gain
        self.y = 0.0
        self.dy = 0.0

    def step(self, u, load_disturbance=0.0):
        # Saturation limit on physical actuator
        u_clamped = np.clip(u, -50.0, 50.0)
        ddy = (self.actuator_gain * u_clamped + load_disturbance - self.damping * self.dy - self.stiffness * self.y) / self.mass
        self.dy += ddy * self.dt
        self.y += self.dy * self.dt
        return self.y


class AdaptivePIDController:
    """PID Controller with MIT-Rule / Residual-Triggered Gain Adaptation."""
    def __init__(self, dt, kp, ki, kd, adaptive=True):
        self.dt = dt
        self.kp_base = kp
        self.ki_base = ki
        self.kd_base = kd
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.adaptive = adaptive
        self.integral = 0.0
        self.prev_error = 0.0
        self.adaptation_factor = 1.0

    def compute(self, setpoint, measured_state, state_rate, fault_severity=0.0):
        error = setpoint - measured_state

        if self.adaptive:
            # Online gain scheduling & error-driven adaptation
            target_boost = 1.0 + 1.45 * fault_severity + 0.15 * np.tanh(abs(error) / 10.0)
            self.adaptation_factor += 0.08 * (target_boost - self.adaptation_factor)
            self.kp = self.kp_base * self.adaptation_factor
            self.ki = self.ki_base * (1.0 + 1.8 * fault_severity)
            self.kd = self.kd_base * np.sqrt(self.adaptation_factor)

        # Anti-windup clamping
        self.integral = np.clip(self.integral + error * self.dt, -30.0, 30.0)
        derivative = -state_rate if self.adaptive else (error - self.prev_error) / self.dt
        self.prev_error = error

        u = self.kp * error + self.ki * self.integral + self.kd * derivative
        return u

# ==========================================
# 3. Sidebar Simulation Controls
# ==========================================
st.sidebar.header("⚙️ System & Fault Parameters")

sim_duration = st.sidebar.slider("Simulation Duration (s)", 10.0, 30.0, 20.0, 1.0)
setpoint_val = st.sidebar.slider("Target Setpoint", 20.0, 100.0, 60.0, 5.0)
sensor_noise_std = st.sidebar.slider("Sensor Noise StdDev (σ)", 0.1, 5.0, 1.5, 0.1)

st.sidebar.markdown("---")
st.sidebar.subheader("🚨 Fault Injection Scenario")
fault_type = st.sidebar.selectbox(
    "Injected Physical Fault",
    [
        "Actuator Degradation (-65% Efficiency)",
        "Sudden External Load Shock (+25 N)",
        "Sensor Noise Burst + Actuator Loss",
        "No Fault (Nominal Operation)"
    ]
)
fault_time = st.sidebar.slider("Fault Injection Time (s)", 3.0, sim_duration - 3.0, 8.0, 0.5)

st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Base Controller Gains")
kp_init = st.sidebar.number_input("Base Kp", 0.5, 10.0, 2.2, 0.1)
ki_init = st.sidebar.number_input("Base Ki", 0.1, 5.0, 0.9, 0.1)
kd_init = st.sidebar.number_input("Base Kd", 0.1, 5.0, 1.1, 0.1)

# ==========================================
# 4. Run Comparative Simulation
# ==========================================
dt = 0.02
steps = int(sim_duration / dt)
time_arr = np.linspace(0, sim_duration, steps)

plant_std = SecondOrderPlant(dt)
plant_zino = SecondOrderPlant(dt)

pid_std = AdaptivePIDController(dt, kp_init, ki_init, kd_init, adaptive=False)
pid_zino = AdaptivePIDController(dt, kp_init, ki_init, kd_init, adaptive=True)

kf = KalmanFilter1D(dt, process_var=0.05, measurement_var=sensor_noise_std**2)

np.random.seed(42)

y_std_hist, y_zino_hist, y_noisy_hist, y_kf_hist = [], [], [], []
u_std_hist, u_zino_hist, fault_score_hist, kp_hist = [], [], [], []

fault_severity_est = 0.0
fault_detected_time = None

for t in time_arr:
    # Determine active fault conditions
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

    # 1. Standard PID Loop (Raw Noisy Sensor, Fixed Gains)
    z_std = plant_std.y + np.random.normal(0, sensor_noise_std * noise_mult)
    u_std = pid_std.compute(setpoint_val, z_std, 0.0)
    y_std = plant_std.step(u_std, load_dist)

    # 2. ZINO Adaptive Loop (Kalman Filter + FDI + Adaptive PID)
    z_zino = plant_zino.y + np.random.normal(0, sensor_noise_std * noise_mult)
    y_est, dy_est, norm_res = kf.step(z_zino)

    # Fault Detection & Severity Estimation Logic
    tracking_err = abs(setpoint_val - y_est)
    if t > 2.0 and (tracking_err > 4.5 or norm_res > 2.4):
        fault_severity_est = min(1.0, fault_severity_est + 0.04)
        if fault_detected_time is None and t >= fault_time:
            fault_detected_time = t
    else:
        fault_severity_est = max(0.0, fault_severity_est - 0.01)

    u_zino = pid_zino.compute(setpoint_val, y_est, dy_est, fault_severity_est)
    y_zino = plant_zino.step(u_zino, load_dist)

    # Record Telemetry
    y_std_hist.append(y_std)
    y_zino_hist.append(y_zino)
    y_noisy_hist.append(z_zino)
    y_kf_hist.append(y_est)
    u_std_hist.append(u_std)
    u_zino_hist.append(u_zino)
    fault_score_hist.append(fault_severity_est * 100.0)
    kp_hist.append(pid_zino.kp)

# ==========================================
# 5. Performance Metrics Calculation (IAE / RMSE)
# ==========================================
post_fault_mask = time_arr >= fault_time
rmse_std = np.sqrt(np.mean((setpoint_val - np.array(y_std_hist)[post_fault_mask])**2))
rmse_zino = np.sqrt(np.mean((setpoint_val - np.array(y_zino_hist)[post_fault_mask])**2))
improvement_pct = max(0.0, ((rmse_std - rmse_zino) / max(rmse_std, 1e-6)) * 100.0)
noise_reduction = (1.0 - np.std(np.array(y_kf_hist) - np.array(y_zino_hist)) / max(np.std(np.array(y_noisy_hist) - np.array(y_zino_hist)), 1e-6)) * 100.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Standard PID Post-Fault RMSE", f"{rmse_std:.2f}", delta="Uncompensated", delta_color="inverse")
col2.metric("ZINO Adaptive Post-Fault RMSE", f"{rmse_zino:.2f}", delta=f"-{improvement_pct:.1f}% Error Reduction")
col3.metric("Kalman Noise Suppression", f"{max(0.0, noise_reduction):.1f}%", delta="State Estimation")
col4.metric("FDI Detection Latency", f"{(fault_detected_time - fault_time):.2f} s" if fault_detected_time else "Nominal", delta="Real-Time Isolation")

# ==========================================
# 6. Interactive Visualization
# ==========================================
fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=("System State Response: ZINO Adaptive Control vs. Classical PID", "Real-Time Fault Severity Index & Adaptive Gain (Kp) Scheduling")
)

# Top Plot: System Response
fig.add_trace(go.Scatter(x=time_arr, y=[setpoint_val]*steps, name="Target Setpoint", line=dict(color="#FFFFFF", dash="dash")), row=1, col=1)
fig.add_trace(go.Scatter(x=time_arr, y=y_noisy_hist, name="Raw Noisy Sensor", mode="markers", marker=dict(size=3, color="rgba(160,170,178,0.35)")), row=1, col=1)
fig.add_trace(go.Scatter(x=time_arr, y=y_std_hist, name="Classical Fixed PID", line=dict(color="#FF4B4B", width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=time_arr, y=y_zino_hist, name="ZINO Adaptive + Kalman", line=dict(color="#00D4AA", width=3)), row=1, col=1)

if fault_type != "No Fault (Nominal Operation)":
    fig.add_vline(x=fault_time, line_width=2, line_dash="dot", line_color="#FFA500", annotation_text="Fault Injected", row=1, col=1)

# Bottom Plot: Fault Estimation & Adaptive Gain
fig.add_trace(go.Scatter(x=time_arr, y=fault_score_hist, name="Estimated Fault Severity (%)", fill="tozeroy", line=dict(color="#FFA500")), row=2, col=1)
fig.add_trace(go.Scatter(x=time_arr, y=kp_hist, name="Adaptive Gain Kp(t)", line=dict(color="#3B82F6", width=2)), row=2, col=1)

fig.update_layout(height=620, template="plotly_dark", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
fig.update_xaxes(title_text="Time (seconds)", row=2, col=1)
fig.update_yaxes(title_text="Physical State", row=1, col=1)
fig.update_yaxes(title_text="Severity / Gain", row=2, col=1)

st.plotly_chart(fig, use_container_width=True)
