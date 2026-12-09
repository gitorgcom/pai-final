# SPDX-License-Identifier: AGPL-3.0-or-later
"""犬と猫 (人ではない動物) のモデルと、歩くアニメーション.

AI が人だけを警報の対象にできているかを確かめるため、反応半径の中や周りを犬と猫が歩き回る。
形は MuJoCo の基本図形 (楕円体・球・カプセル・箱) の組み合わせ。侵入者と同じく mocap ボディで動かし、
4 本の脚は歩く周期に合わせて振る (対角の脚が同時に動く速歩)。
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .config import AnimalCfg


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


ANIMAL_MATERIALS = """
    <material name="fur_brown" rgba="0.55 0.36 0.20 1" specular="0.1"/>
    <material name="fur_gold" rgba="0.82 0.62 0.36 1" specular="0.1"/>
    <material name="fur_gray" rgba="0.50 0.50 0.53 1" specular="0.1"/>
    <material name="fur_orange" rgba="0.88 0.52 0.20 1" specular="0.1"/>
    <material name="fur_white" rgba="0.92 0.90 0.86 1" specular="0.1"/>
    <material name="fur_dark" rgba="0.12 0.10 0.09 1" specular="0.2"/>"""

# 種類ごとの寸法 [m]: 胴の中心の高さ、胴の半径 (前後, 左右, 上下)、脚の付け根の前後・左右の位置、脚の太さ
# (脚は胴の下から地面まで伸ばすので、長さは胴の高さで決まる)
SHAPES = {
    "dog": dict(body_z=0.40, body=(0.28, 0.12, 0.13), leg_x=0.19, leg_y=0.08, leg_r=0.035),
    "cat": dict(body_z=0.22, body=(0.20, 0.075, 0.08), leg_x=0.13, leg_y=0.05, leg_r=0.02),
}


def animal_xml(i: int, a: AnimalCfg) -> str:
    s = SHAPES[a.kind]
    bz, (bx, by, bh), lx, ly, lr = s["body_z"], s["body"], s["leg_x"], s["leg_y"], s["leg_r"]
    x0, y0 = a.waypoints[0]
    c, dark = a.color, "fur_dark"
    legs = []
    for k, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        legs.append(f"""
        <body name="animal_{i}_leg{k}" pos="{sx * lx:.3f} {sy * ly:.3f} {bz - 0.4 * bh:.3f}">
          <joint name="animal_{i}_leg{k}" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="{lr}" fromto="0 0 0 0 0 {-(bz - 0.4 * bh - lr):.3f}" material="{c}"/>
          <geom type="sphere" size="{lr * 1.25:.3f}" pos="0.01 0 {-(bz - 0.4 * bh - lr):.3f}" material="{c}"/>
        </body>""")
    if a.kind == "dog":
        head = f"""
        <geom type="ellipsoid" size="0.12 0.11 0.12" pos="{bx * 0.85:.3f} 0 {bz + 0.03:.3f}" material="{c}"/>
        <geom type="sphere" size="0.105" pos="{bx + 0.08:.3f} 0 {bz + 0.15:.3f}" material="{c}"/>
        <geom type="ellipsoid" size="0.08 0.055 0.05" pos="{bx + 0.18:.3f} 0 {bz + 0.11:.3f}" material="fur_white"/>
        <geom type="sphere" size="0.022" pos="{bx + 0.26:.3f} 0 {bz + 0.13:.3f}" material="{dark}"/>
        <geom type="sphere" size="0.014" pos="{bx + 0.15:.3f} 0.05 {bz + 0.19:.3f}" material="{dark}"/>
        <geom type="sphere" size="0.014" pos="{bx + 0.15:.3f} -0.05 {bz + 0.19:.3f}" material="{dark}"/>
        <geom type="ellipsoid" size="0.03 0.025 0.07" pos="{bx + 0.05:.3f} 0.09 {bz + 0.17:.3f}" euler="20 0 0" material="{dark}"/>
        <geom type="ellipsoid" size="0.03 0.025 0.07" pos="{bx + 0.05:.3f} -0.09 {bz + 0.17:.3f}" euler="-20 0 0" material="{dark}"/>
        <geom type="capsule" size="0.025" fromto="{-bx:.3f} 0 {bz + 0.03:.3f} {-bx - 0.14:.3f} 0 {bz + 0.16:.3f}" material="{c}"/>"""
    else:
        head = f"""
        <geom type="sphere" size="0.075" pos="{bx + 0.05:.3f} 0 {bz + 0.09:.3f}" material="{c}"/>
        <geom type="ellipsoid" size="0.035 0.03 0.025" pos="{bx + 0.11:.3f} 0 {bz + 0.07:.3f}" material="fur_white"/>
        <geom type="sphere" size="0.01" pos="{bx + 0.145:.3f} 0 {bz + 0.08:.3f}" material="{dark}"/>
        <geom type="sphere" size="0.011" pos="{bx + 0.11:.3f} 0.032 {bz + 0.11:.3f}" material="{dark}"/>
        <geom type="sphere" size="0.011" pos="{bx + 0.11:.3f} -0.032 {bz + 0.11:.3f}" material="{dark}"/>
        <geom type="box" size="0.018 0.006 0.03" pos="{bx + 0.04:.3f} 0.045 {bz + 0.16:.3f}" euler="-15 0 0" material="{c}"/>
        <geom type="box" size="0.018 0.006 0.03" pos="{bx + 0.04:.3f} -0.045 {bz + 0.16:.3f}" euler="15 0 0" material="{c}"/>
        <geom type="capsule" size="0.014" fromto="{-bx:.3f} 0 {bz + 0.02:.3f} {-bx - 0.12:.3f} 0 {bz + 0.12:.3f}" material="{c}"/>
        <geom type="capsule" size="0.014" fromto="{-bx - 0.12:.3f} 0 {bz + 0.12:.3f} {-bx - 0.15:.3f} 0 {bz + 0.26:.3f}" material="{c}"/>"""
    return f"""
    <body name="animal_{i}" mocap="true" pos="{x0} {y0} 0">
        <geom type="ellipsoid" size="{bx} {by} {bh}" pos="0 0 {bz}" material="{c}"/>{head}{"".join(legs)}
    </body>"""


class AnimalWalker:
    """1 匹の動物を、決めた点を順に回るように歩かせる."""

    def __init__(self, model: mujoco.MjModel, i: int, a: AnimalCfg, phase0: float = 0.0):
        self.cfg = a
        self.mocap = model.body(f"animal_{i}").mocapid[0]
        self.qadr = [model.jnt_qposadr[model.joint(f"animal_{i}_leg{k}").id] for k in range(4)]
        self.dadr = [model.jnt_dofadr[model.joint(f"animal_{i}_leg{k}").id] for k in range(4)]
        self.pos = np.array(a.waypoints[0], dtype=float)
        self.idx = 1 % len(a.waypoints)
        nxt = np.array(a.waypoints[self.idx]) - self.pos
        self.yaw = math.atan2(nxt[1], nxt[0])
        self.phase = phase0
        self.stride = 0.5 if a.kind == "dog" else 0.3      # 1 歩行周期で進む距離 [m]

    def step(self, dt: float):
        goal = np.array(self.cfg.waypoints[self.idx], dtype=float)
        d = goal - self.pos
        dist = float(np.linalg.norm(d))
        step = self.cfg.speed * dt
        if dist <= step:
            self.pos = goal
            self.idx = (self.idx + 1) % len(self.cfg.waypoints)
        else:
            self.pos = self.pos + d / dist * step
            err = _wrap(math.atan2(d[1], d[0]) - self.yaw)
            self.yaw += max(-4.0 * dt, min(4.0 * dt, err))
        self.phase = (self.phase + 2 * math.pi * self.cfg.speed / self.stride * dt) % (2 * math.pi)

    def apply(self, data: mujoco.MjData):
        swing = 0.45 * math.sin(self.phase)
        for k, (q, dq) in enumerate(zip(self.qadr, self.dadr)):
            data.qpos[q] = swing if k in (0, 3) else -swing    # 右前と左後ろ、左前と右後ろが同時に動く
            data.qvel[dq] = 0.0
        bob = 0.01 * abs(math.cos(self.phase))
        data.mocap_pos[self.mocap] = [self.pos[0], self.pos[1], bob]
        data.mocap_quat[self.mocap] = [math.cos(self.yaw / 2), 0, 0, math.sin(self.yaw / 2)]


class AnimalHerd:
    def __init__(self, model: mujoco.MjModel, animals: list[AnimalCfg]):
        self.walkers = [AnimalWalker(model, i, a, phase0=1.3 * i) for i, a in enumerate(animals)]

    def step(self, dt: float):
        for w in self.walkers:
            w.step(dt)

    def apply(self, data: mujoco.MjData):
        for w in self.walkers:
            w.apply(data)

    def positions(self) -> list[np.ndarray]:
        return [w.pos.copy() for w in self.walkers]

    def kinds(self) -> list[str]:
        return [w.cfg.kind for w in self.walkers]
