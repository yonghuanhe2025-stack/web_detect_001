from __future__ import annotations

import numpy as np


class CVKalman3D:
    """Constant-velocity Kalman filter in 3D (ENU meters).

    State: [x,y,z,vx,vy,vz]
    Meas : [x,y,z]
    """

    def __init__(self, q_pos: float = 0.8, q_vel: float = 1.5, r_pos: float = 4.0):
        self.q_pos = float(q_pos)
        self.q_vel = float(q_vel)
        self.r_pos = float(r_pos)

        self.x = None  # (6,)
        self.P = None  # (6,6)

    def reset(self):
        self.x = None
        self.P = None

    def init(self, p: np.ndarray):
        p = np.asarray(p, dtype=np.float64).reshape(3)
        self.x = np.zeros(6, dtype=np.float64)
        self.x[:3] = p
        self.P = np.eye(6, dtype=np.float64) * 10.0

    def predict(self, dt: float):
        if self.x is None:
            return
        dt = float(max(1e-3, dt))
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        # simple diagonal process noise
        Q = np.diag([
            self.q_pos * dt,
            self.q_pos * dt,
            self.q_pos * dt,
            self.q_vel * dt,
            self.q_vel * dt,
            self.q_vel * dt,
        ]).astype(np.float64)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z: np.ndarray):
        z = np.asarray(z, dtype=np.float64).reshape(3)
        if self.x is None:
            self.init(z)
            return self.x[:3].copy()

        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0
        R = np.eye(3, dtype=np.float64) * self.r_pos

        y = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float64)
        self.P = (I - K @ H) @ self.P
        return self.x[:3].copy()


def gate_jump(prev_p: np.ndarray, new_p: np.ndarray, dt: float, v_max: float, margin: float = 1.0) -> bool:
    """Return True if the new point should be accepted."""
    if prev_p is None:
        return True
    dt = float(max(1e-3, dt))
    v_max = float(max(0.1, v_max))
    prev_p = np.asarray(prev_p, dtype=np.float64).reshape(3)
    new_p = np.asarray(new_p, dtype=np.float64).reshape(3)
    dist = float(np.linalg.norm(new_p - prev_p))
    return dist <= (v_max * dt + float(margin))
