# SPDX-License-Identifier: AGPL-3.0-or-later
"""ニワトリタレット (パン・チルト 2 自由度) の運動学.

  台座(固定) ─ パン関節 (z 軸まわり) ─ 首 ─ チルト関節 (水平軸まわり) ─ 頭 (照準方向 = 頭の +x)

順運動学 (FK): 関節角 (pan, tilt) → 頭の位置と照準方向
逆運動学 (IK): 狙いたい点 p → 関節角 (pan, tilt)  ※ 2 自由度なので解析的に解ける
軌道生成     : 目標角へいきなり飛ばず、最大角速度で制限 (スルーレート制限) した参照角を
              MuJoCo の位置アクチュエータ (PD 制御) へ渡す
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .scene import NECK_X, NECK_Z, PEDESTAL_H


def wrap_angle(a: float) -> float:
    """角度を [-pi, pi) に正規化."""
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class TurretGeometry:
    x: float
    y: float
    base_yaw: float                    # 台座の向き [rad]
    pivot_h: float = PEDESTAL_H + NECK_Z
    neck_x: float = NECK_X

    def forward_kinematics(self, pan: float, tilt: float):
        """関節角 → (チルト軸の位置, 照準方向の単位ベクトル)."""
        yaw = self.base_yaw + pan
        pivot = np.array([self.x + self.neck_x * math.cos(yaw),
                          self.y + self.neck_x * math.sin(yaw),
                          self.pivot_h])
        direction = np.array([math.cos(tilt) * math.cos(yaw),
                              math.cos(tilt) * math.sin(yaw),
                              math.sin(tilt)])
        return pivot, direction

    def inverse_kinematics(self, target: np.ndarray):
        """狙う点 → (pan, tilt).

        首はパン軸から前方 neck_x だけずれているが、パン角が目標方向を向いたとき
        首も「パン軸と目標を結ぶ直線」上に乗るので、
          pan  = atan2(dy, dx) - base_yaw
          tilt = atan2(dz, 水平距離 - neck_x)
        で厳密に解ける。
        """
        dx, dy = target[0] - self.x, target[1] - self.y
        pan = wrap_angle(math.atan2(dy, dx) - self.base_yaw)
        horiz = max(math.hypot(dx, dy) - self.neck_x, 0.05)
        tilt = math.atan2(target[2] - self.pivot_h, horiz)
        return pan, tilt


def aim_error_deg(pivot: np.ndarray, direction: np.ndarray, target: np.ndarray) -> float:
    """照準方向と「頭 → 目標」方向のなす角 [deg]."""
    v = target - pivot
    c = float(np.dot(direction, v) / (np.linalg.norm(direction) * np.linalg.norm(v) + 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class SlewLimiter:
    """参照角を最大角速度で目標へ近づける (pan 用に角度の巻き戻しにも対応)."""

    def __init__(self, init: float, max_speed: float, wrap: bool):
        self.ref = init
        self.max_speed = max_speed
        self.wrap = wrap

    def step(self, goal: float, dt: float) -> float:
        err = wrap_angle(goal - self.ref) if self.wrap else goal - self.ref
        lim = self.max_speed * dt
        self.ref += max(-lim, min(lim, err))   # 最短回転方向に、制限付きで追従
        return self.ref
