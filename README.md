# ZINO Neuro-Adaptive Control & Fault-Tolerant Simulator

A real-time control systems engineering simulator built with **Python**, **NumPy**, **Pandas**, **Plotly**, and **Streamlit**, modeling a second-order physical plant with discrete Kalman state estimation, residual-based fault detection and isolation (FDI), and adaptive PID gain scheduling.

**Developer:** Ismail Hasasna

## Key Capabilities
- **Second-Order Plant Dynamics:** Models mass, damping, stiffness, actuator saturation, and external load disturbances.
- **Discrete Kalman Filter:** Estimates system state and rate from noisy sensor measurements while generating normalized innovation residuals.
- **Fault Detection & Isolation (FDI):** Tracks real-time fault severity and detection latency across actuator degradation, external load shocks, and sensor noise bursts.
- **Adaptive PID Control:** Dynamically adjusts controller gains in response to tracking error and estimated fault severity, compared side-by-side against a classical fixed-gain PID controller.

## Installation & Run
```bash
pip install -r requirements.txt
streamlit run app.py
