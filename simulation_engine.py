import numpy as np


class KalmanFilter1D:
    def __init__(self, dt=0.02, q_pos=1e-4, q_vel=1e-3, r_meas=1e-2):
        self.dt = dt
        self.x = np.array([[0.0], [0.0]])
        self.F = np.array([[1.0, dt], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.Q = np.array([[q_pos, 0.0], [0.0, q_vel]])
        self.R = np.array([[r_meas]])
        self.P = np.eye(2) * 0.5

    def reset(self):
        self.x = np.array([[0.0], [0.0]])
        self.P = np.eye(2) * 0.5

    def step(self, z_meas):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        y = np.array([[z_meas]]) - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P
        return float(self.x[0, 0]), float(self.x[1, 0]), float(y[0, 0])


def run_simulation(
    duration=12.0,
    dt=0.02,
    setpoint=1.0,
    kp=2.2,
    ki=0.9,
    kd=0.35,
    adaptive=True,
    fault_time=6.0,
    fault_type="Sensor Bias",
    fault_magnitude=0.35,
    noise_std=0.03,
):
    steps = int(duration / dt)
    t = np.arange(steps) * dt
    kf = KalmanFilter1D(dt=dt)

    y_true = 0.0
    v_true = 0.0
    integral = 0.0
    prev_err = 0.0

    k_gain = 1.0
    damping = 0.8
    tau = 0.35

    out = {
        "time": t,
        "setpoint": np.full(steps, setpoint),
        "y_true": np.zeros(steps),
        "y_est": np.zeros(steps),
        "u": np.zeros(steps),
        "residual": np.zeros(steps),
        "fault_flag": np.zeros(steps, dtype=int),
    }

    for i in range(steps):
        cur_t = t[i]
        fault_active = cur_t >= fault_time
        sensor_bias = fault_magnitude if (fault_active and fault_type == "Sensor Bias") else 0.0
        actuator_loss = max(0.15, 1.0 - fault_magnitude) if (fault_active and fault_type == "Actuator Loss") else 1.0
        plant_drift = (1.0 + fault_magnitude) if (fault_active and fault_type == "Plant Drift") else 1.0

        y_meas = y_true + sensor_bias + np.random.normal(0.0, noise_std)
        y_est, _, innov = kf.step(y_meas)

        err = setpoint - y_est
        integral += err * dt
        deriv = (err - prev_err) / dt if i > 0 else 0.0
        prev_err = err

        u_cmd = kp * err + ki * integral + kd * deriv
        if adaptive and abs(innov) > 4.5 * noise_std:
            u_cmd = u_cmd * 1.15

        u_applied = np.clip(u_cmd * actuator_loss, -5.0, 5.0)
        acc = (k_gain * u_applied - 2.0 * damping * v_true - y_true * plant_drift) / tau
        v_true += acc * dt
        y_true += v_true * dt

        detected = 1 if (fault_active and abs(innov) > 4.0 * noise_std) else 0
        out["y_true"][i] = y_true
        out["y_est"][i] = y_est
        out["u"][i] = u_applied
        out["residual"][i] = innov
        out["fault_flag"][i] = detected

    out["iae"] = float(np.sum(np.abs(out["setpoint"] - out["y_true"])) * dt)
    out["max_overshoot"] = float(max(0.0, (np.max(out["y_true"]) - setpoint) / max(abs(setpoint), 1e-6) * 100.0))
    return out
