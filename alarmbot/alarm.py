# SPDX-License-Identifier: AGPL-3.0-or-later
"""警報の状態遷移 (ヒステリシス付き) と、侵入者位置の追跡フィルタ."""
from __future__ import annotations

from enum import Enum

import numpy as np


class AlarmState(Enum):
    IDLE = "IDLE"
    ALERT = "ALERT"


class AlarmLogic:
    """距離で警報を ON/OFF する状態機械.

    IDLE  --(距離 <= radius)-->  ALERT
    ALERT --(距離 >  radius + margin、または lost_timeout 秒 検出なし)--> IDLE
    ON と OFF のしきい値をずらす (ヒステリシス) ことで、境界付近で警報が
    鳴ったり止まったりを繰り返す「チャタリング」を防ぐ。
    """

    def __init__(self, radius: float, margin: float, lost_timeout: float):
        self.radius = radius
        self.release = radius + margin
        self.lost_timeout = lost_timeout
        self.state = AlarmState.IDLE
        self.last_seen = -1e9
        self.last_dist: float | None = None
        self.alert_started = 0.0
        self.events: list[tuple[float, str]] = []

    def measure(self, t: float, dist: float | None):
        """検出結果 (最も近い人物までの距離, 見つからなければ None) を入力."""
        self.last_dist = dist
        if dist is not None:
            self.last_seen = t
            if self.state == AlarmState.IDLE and dist <= self.radius:
                self._set(t, AlarmState.ALERT, f"侵入検知 {dist:.2f} m")
            elif self.state == AlarmState.ALERT and dist > self.release:
                self._set(t, AlarmState.IDLE, f"範囲外 {dist:.2f} m")
        self.tick(t)

    def tick(self, t: float):
        if self.state == AlarmState.ALERT and t - self.last_seen > self.lost_timeout:
            self._set(t, AlarmState.IDLE, "見失った")

    def _set(self, t: float, s: AlarmState, why: str):
        self.state = s
        if s == AlarmState.ALERT:
            self.alert_started = t
        self.events.append((t, f"{s.value}: {why}"))


class TargetTracker:
    """α-β フィルタ: 5 Hz 程度の検出結果を平滑化し、検出の合間は速度で位置を予測する."""

    def __init__(self, alpha: float = 0.6, beta: float = 0.25, max_speed: float = 4.0,
                 reset_after: float = 1.5):
        self.alpha, self.beta = alpha, beta
        self.max_speed = max_speed
        self.reset_after = reset_after
        self.x: np.ndarray | None = None
        self.v = np.zeros(2)
        self.t = 0.0

    def update(self, t: float, z: np.ndarray):
        z = np.asarray(z, dtype=float)
        if self.x is None or t - self.t > self.reset_after:
            self.x, self.v, self.t = z.copy(), np.zeros(2), t
            return
        dt = max(t - self.t, 1e-3)
        pred = self.x + self.v * dt
        r = z - pred                                  # 予測と観測のずれ (残差)
        self.x = pred + self.alpha * r
        self.v = self.v + (self.beta / dt) * r
        sp = np.linalg.norm(self.v)
        if sp > self.max_speed:
            self.v *= self.max_speed / sp
        self.t = t

    def predict(self, t: float) -> np.ndarray | None:
        if self.x is None:
            return None
        return self.x + self.v * min(max(t - self.t, 0.0), 0.5)
