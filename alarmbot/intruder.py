# SPDX-License-Identifier: AGPL-3.0-or-later
"""侵入者 (人型モデル) の移動と歩行・走行アニメーション.

侵入者は mocap ボディ (位置と姿勢をプログラムから直接与える物体) として動かし、
手足の関節角は歩行周期 (位相) に合わせた正弦波で与える。
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .config import Waypoint
from .kinematics import wrap_angle

JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_hip", "r_hip", "l_knee", "r_knee"]


class IntruderAnimator:
    def __init__(self, model: mujoco.MjModel, start, waypoints: list[Waypoint], loop: bool, bot_xy):
        self.mocap = model.body("intruder").mocapid[0]
        self.qadr = {j: model.jnt_qposadr[model.joint(j).id] for j in JOINTS}
        self.dadr = {j: model.jnt_dofadr[model.joint(j).id] for j in JOINTS}
        self.start = np.array(start, dtype=float)
        self.wps = waypoints
        self.loop = loop
        self.bot_xy = np.asarray(bot_xy, dtype=float)
        self.reset()

    def reset(self):
        self.pos = self.start.copy()
        first = self.wps[0] if self.wps else None
        self.yaw = math.atan2(first.y - self.pos[1], first.x - self.pos[0]) if first else 0.0
        self.idx = 0
        self.wait_left = 0.0
        self.phase = 0.0
        self.speed = 0.0      # 現在の移動速度 (アニメーション振幅に使う)
        self.amp = 0.0
        self.finished = False
        self.auto = True            # True: シナリオどおり / False: クリック操作
        self.manual_goal: np.ndarray | None = None
        self.manual_speed = 1.0

    # ------------------------------------------------------------------ クリック操作
    def set_goal(self, x: float, y: float, speed: float):
        """クリックされた地点へ移動させる (シナリオ再生は止める)."""
        self.auto = False
        self.manual_goal = np.array([x, y], dtype=float)
        self.manual_speed = speed

    def start_auto(self):
        """シナリオ再生を最初から始める (今いる場所から 1 番目の点へ向かう)."""
        self.auto = True
        self.manual_goal = None
        self.idx = 0
        self.wait_left = 0.0
        self.finished = False

    # ------------------------------------------------------------------
    def step(self, dt: float):
        moving_speed = 0.0
        if not self.auto:
            if self.manual_goal is not None:
                d = self.manual_goal - self.pos
                dist = float(np.linalg.norm(d))
                step = self.manual_speed * dt
                if dist <= step:
                    self.pos = self.manual_goal.copy()
                    self.manual_goal = None
                else:
                    self.pos = self.pos + d / dist * step
                    moving_speed = self.manual_speed
                    self._turn_to(math.atan2(d[1], d[0]), dt)
        elif not self.finished and self.wps:
            wp = self.wps[self.idx]
            if self.wait_left > 0:
                self.wait_left -= dt
                if self.wait_left <= 0:
                    self._next()
                # 立ち止まっている間は アラームボットの方を向く
                to_bot = self.bot_xy - self.pos
                self._turn_to(math.atan2(to_bot[1], to_bot[0]), dt)
            else:
                goal = np.array([wp.x, wp.y])
                d = goal - self.pos
                dist = float(np.linalg.norm(d))
                step = wp.speed * dt
                if dist <= step:
                    self.pos = goal
                    self.wait_left = wp.wait if wp.wait > 0 else 1e-6
                else:
                    self.pos = self.pos + d / dist * step
                    moving_speed = wp.speed
                    self._turn_to(math.atan2(d[1], d[0]), dt)
        # 速度・振幅はなめらかに変化させる
        self.speed += (moving_speed - self.speed) * min(1.0, 6 * dt)
        target_amp = 1.0 if moving_speed > 0 else 0.0
        self.amp += (target_amp - self.amp) * min(1.0, 5 * dt)
        stride = 1.3 if self.speed < 1.6 else 2.4        # 1 歩行周期で進む距離 [m]
        self.phase = (self.phase + 2 * math.pi * self.speed / stride * dt) % (2 * math.pi)

    def _next(self):
        self.idx += 1
        if self.idx >= len(self.wps):
            if self.loop:
                self.idx = 0
            else:
                self.idx = len(self.wps) - 1
                self.finished = True
        self.wait_left = 0.0

    def _turn_to(self, goal_yaw: float, dt: float, rate: float = 5.0):
        err = wrap_angle(goal_yaw - self.yaw)
        self.yaw += max(-rate * dt, min(rate * dt, err))

    # ------------------------------------------------------------------
    def apply(self, data: mujoco.MjData):
        running = self.speed > 1.6
        a = self.amp
        hip_amp = (0.62 if running else 0.38) * a
        knee_amp = (1.25 if running else 0.65) * a
        elbow = -(1.35 if running else 0.25) * max(a, 0.15)
        ph = self.phase
        q = {}
        for side, p in (("l", ph), ("r", ph + math.pi)):
            q[f"{side}_hip"] = hip_amp * math.sin(p)                    # 正 = 脚が後ろへ
            q[f"{side}_knee"] = knee_amp * max(0.0, -math.cos(p)) + 0.05 * a
        q["l_shoulder"] = -0.9 * q["l_hip"]     # 腕は反対側の脚と同じ向きに振る
        q["r_shoulder"] = -0.9 * q["r_hip"]
        q["l_elbow"] = elbow
        q["r_elbow"] = elbow
        for j, v in q.items():
            data.qpos[self.qadr[j]] = v
            data.qvel[self.dadr[j]] = 0.0

        lean = (0.16 if running else 0.04) * a                          # 前傾
        bob = (0.035 if running else 0.015) * a * abs(math.cos(ph))     # 上下動
        data.mocap_pos[self.mocap] = [self.pos[0], self.pos[1], bob]
        # yaw (z 軸回転) → lean (y 軸回転) の順の四元数
        cy, sy = math.cos(self.yaw / 2), math.sin(self.yaw / 2)
        cp, sp = math.cos(lean / 2), math.sin(lean / 2)
        data.mocap_quat[self.mocap] = [cy * cp, -sy * sp, cy * sp, sy * cp]

    def chest_point(self, height: float) -> np.ndarray:
        return np.array([self.pos[0], self.pos[1], height])
