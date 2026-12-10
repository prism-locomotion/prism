"""Unitree Go2 leg geometry and analytic forward kinematics (numpy, batched).

Conventions:
  * base frame: x forward, y left, z up
  * legs ordered FL, FR, RL, RR; each leg hip (abduction, axis x), thigh (pitch, axis y), calf (pitch, axis y)
  * the thigh joint is offset laterally from the hip joint by L_HIP (towards +y for left legs)
  * both the thigh and calf links are 0.213 m long
"""
import numpy as np

L_HIP = 0.0955
L_THIGH = 0.213
L_CALF = 0.213

LEG_NAMES = ["FL", "FR", "RL", "RR"]
# hip (abduction) joint positions in the base frame
HIP_POS = np.array([
    [0.1934, 0.0465, 0.0],
    [0.1934, -0.0465, 0.0],
    [-0.1934, 0.0465, 0.0],
    [-0.1934, -0.0465, 0.0],
])
SIDE_SIGN = np.array([1.0, -1.0, 1.0, -1.0])  # +1 for left legs
DEFAULT_DOF_POS = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])
DOF_NAMES = [f"{leg}_{j}_joint" for leg in LEG_NAMES for j in ("hip", "thigh", "calf")]


def leg_fk(q: np.ndarray, side: float) -> np.ndarray:
    """Foot position in the hip-joint frame. q (..., 3) = (hip, thigh, calf)."""
    q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2]
    x = -L_THIGH * np.sin(q2) - L_CALF * np.sin(q2 + q3)
    zp = -L_THIGH * np.cos(q2) - L_CALF * np.cos(q2 + q3)
    yp = side * L_HIP
    y = yp * np.cos(q1) - zp * np.sin(q1)
    z = yp * np.sin(q1) + zp * np.cos(q1)
    return np.stack([x, y, z], axis=-1)


def feet_fk(dof_pos: np.ndarray) -> np.ndarray:
    """dof_pos (..., 12) -> foot positions in the base frame (..., 4, 3)."""
    out = []
    for i in range(4):
        q = dof_pos[..., 3 * i:3 * i + 3]
        out.append(leg_fk(q, SIDE_SIGN[i]) + HIP_POS[i])
    return np.stack(out, axis=-2)
