# SPDX-License-Identifier: AGPL-3.0-or-later
"""MuJoCo のシーン (MJCF XML) を設定値から生成する.

座標系: z が上、x 軸方向が yaw = 0。
geom group の使い分け:
  0 : 実体 (検出カメラにも写る)
  2 : 可視化専用 (反応半径の円、レーザー照準線など)。検出カメラでは描画しない

デザインについて: アラームボット (地面に置く小さな半透明のドーム) とニワトリタレット (三脚の小型タレット) は、
MuJoCo の基本図形 (球・楕円体・円柱・箱など) を組み合わせて作ったオリジナル形状。外部の 3D モデルや画像は使っていない。
タレットはニワトリをモチーフにしている (トサカ型のフィン、くちばし型のスピーカー、尾羽のようなアンテナ)。
"""
from __future__ import annotations

import math

import numpy as np

from .animals import ANIMAL_MATERIALS, animal_xml
from .config import Config

# ---- タレット形状の寸法 (kinematics.py の逆運動学でも使う)
PEDESTAL_H = 0.40     # 三脚の上面 (= パン軸の原点) の高さ [m]
NECK_X = 0.03         # パン軸から首 (チルト軸) までの前方オフセット [m]
NECK_Z = 0.17         # パン軸原点から首 (チルト軸) までの高さ [m]
LASER_START = 0.17    # チルト軸からレーザー始点 (目) までの距離 [m]

# ---- 関節の PD ゲインと粘性 (位置アクチュエータ: トルク = kp(参照角 - 角度) - kv*角速度)
PAN_KP, PAN_KV, PAN_DAMP = 40.0, 3.0, 1.0
TILT_KP, TILT_KV, TILT_DAMP = 15.0, 0.8, 0.3
BOT_KP, BOT_KV, BOT_DAMP = 8.0, 1.0, 0.3

# ---- アラームボット (地面に置く、小さく半透明で目立たないドーム型デバイス)
BOT_DOME_R = 0.08     # ドームの半径 [m]
BOT_DOME_H = 0.04     # ドームの高さ [m]
BOT_TOP_Z = 0.06      # 頂部 (回転する目) の高さ [m]
BOT_CENTER_Z = BOT_TOP_Z   # ラベル表示用
CAMERA_Z = 0.045      # 検出カメラの高さ [m]

RING_SEGMENTS = 72

# アラームボットの検出カメラ: 60度おきに 6 台、各画角 90度 → 隣同士の視野が重なる。地面すれすれにあるので 30度 上に向ける
# (上に向けているため、重なる角度は見上げる角度で変わり、水平の向きで約 21度)。
# 境界をまたいだ人物も、1.5 m ほど離れていればどれか 1 台に全身が写る
NUM_CAMERAS = 6
CAMERA_FOVY = 90.0
CAMERA_TILT_DEG = 30.0

MATERIALS = """
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.72 0.92" rgb2="0.95 0.97 1.0" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.42 0.55 0.38" rgb2="0.38 0.50 0.34" width="512" height="512" mark="edge" markrgb="0.33 0.43 0.30"/>
    <material name="ground" texture="grid" texrepeat="12 12" reflectance="0.05"/>
    <material name="metal" rgba="0.62 0.64 0.67 1" specular="0.6" shininess="0.8"/>
    <material name="graphite" rgba="0.17 0.18 0.20 1" specular="0.4" shininess="0.6"/>
    <material name="visor" rgba="0.06 0.07 0.09 1" specular="1" shininess="1"/>
    <material name="shell" rgba="0.93 0.93 0.90 1" specular="0.5" shininess="0.7"/>
    <material name="accent" rgba="0.98 0.55 0.12 1" specular="0.3"/>
    <material name="cyan_glow" rgba="0.15 0.85 1.0 1" emission="0.6"/>
    <material name="glow" rgba="0.2 0.3 0.3 1" emission="0.8"/>
    <material name="device" rgba="0.30 0.33 0.30 1" specular="0.25" shininess="0.4"/>
    <material name="device_dark" rgba="0.14 0.15 0.14 1" specular="0.3"/>
    <material name="steel" rgba="0.45 0.47 0.50 1" specular="0.6" shininess="0.7"/>
    <material name="ghost" rgba="1 1 1 0.35" specular="0.8" shininess="0.9"/>
    <material name="ghost_lens" rgba="0.7 0.8 0.85 0.45" specular="1" shininess="1"/>
    <material name="crest" rgba="0.88 0.88 0.86 1" specular="0.3" emission="0"/>
    <texture name="concrete_tex" type="2d" builtin="flat" rgb1="0.62 0.62 0.60" rgb2="0.55 0.55 0.53" mark="random" random="0.25" markrgb="0.50 0.50 0.48" width="256" height="256"/>
    <material name="concrete" texture="concrete_tex" texrepeat="2 2" rgba="1 1 1 1" specular="0.1"/>
    <material name="concrete_dark" rgba="0.45 0.45 0.44 1" specular="0.1"/>
    <material name="wood" rgba="0.62 0.44 0.26 1" specular="0.1"/>
    <material name="wood_dark" rgba="0.42 0.29 0.16 1" specular="0.1"/>
    <material name="wall" rgba="0.82 0.78 0.70 1" specular="0.1"/>
    <material name="wall_gray" rgba="0.66 0.68 0.70 1" specular="0.2"/>
    <material name="roof" rgba="0.45 0.20 0.16 1" specular="0.2"/>
    <material name="roof_gray" rgba="0.35 0.37 0.40 1" specular="0.3"/>
    <material name="window" rgba="0.25 0.38 0.50 1" specular="0.9" shininess="0.9"/>
    <material name="door" rgba="0.30 0.32 0.34 1"/>
    <material name="container" rgba="0.15 0.38 0.55 1" specular="0.3"/>
    <material name="comb" rgba="0.86 0.10 0.10 1" specular="0.3"/>
    <material name="disabled" rgba="0.55 0.55 0.55 1"/>
    <material name="skin" rgba="0.87 0.70 0.58 1"/>
    <material name="hair" rgba="0.18 0.12 0.08 1"/>
    <material name="shirt" rgba="0.80 0.18 0.16 1"/>
    <material name="pants" rgba="0.14 0.20 0.38 1"/>
    <material name="shoes" rgba="0.10 0.08 0.07 1"/>"""


def _ring(prefix: str, cx: float, cy: float, r: float, rgba: str, width: float,
          z: float = 0.012, dashed: bool = False) -> str:
    """円周をカプセルの線分で描く (可視化専用 group 2)."""
    out = []
    for i in range(RING_SEGMENTS):
        if dashed and i % 2:
            continue
        a0 = 2 * math.pi * i / RING_SEGMENTS
        a1 = 2 * math.pi * (i + 1) / RING_SEGMENTS
        x0, y0 = cx + r * math.cos(a0), cy + r * math.sin(a0)
        x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
        out.append(
            f'<geom name="{prefix}_{i}" type="capsule" size="{width}" '
            f'fromto="{x0:.4f} {y0:.4f} {z} {x1:.4f} {y1:.4f} {z}" rgba="{rgba}" group="2"/>')
    return "\n      ".join(out)


def _tripod(r_foot: float, z_top: float, radius: float, foot_mat: str, n: int = 3, phase: float = 60) -> str:
    out = []
    for k in range(n):
        a = math.radians(phase + 360 * k / n)
        fx, fy = r_foot * math.cos(a), r_foot * math.sin(a)
        out.append(f'<geom type="capsule" size="{radius}" fromto="0 0 {z_top} {fx:.3f} {fy:.3f} 0.025" material="graphite"/>')
        out.append(f'<geom type="cylinder" size="{radius * 1.9:.3f} 0.012" pos="{fx:.3f} {fy:.3f} 0.012" material="{foot_mat}"/>')
    return "\n        ".join(out)


# ====================================================================== アラームボット
def _alarmbot(cfg: Config) -> str:
    """地面に置く小さな半透明の白いドーム。存在に気づかれにくいことを優先し、発光もしない."""
    bx, by = cfg.bot_xy
    cams, dots = [], []
    tilt = math.radians(CAMERA_TILT_DEG)
    for k in range(NUM_CAMERAS):
        th = k * 2 * math.pi / NUM_CAMERAS
        fwd = np.array([math.cos(th) * math.cos(tilt), math.sin(th) * math.cos(tilt), math.sin(tilt)])
        right = np.array([math.sin(th), -math.cos(th), 0.0])
        up = np.cross(right, fwd)          # カメラ座標: x=右, y=上, -z=前
        cams.append(
            f'<camera name="det_cam_{k}" pos="{bx + (BOT_DOME_R + 0.01) * math.cos(th):.4f} '
            f'{by + (BOT_DOME_R + 0.01) * math.sin(th):.4f} {CAMERA_Z}" '
            f'xyaxes="{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} {up[0]:.4f} {up[1]:.4f} {up[2]:.4f}" '
            f'fovy="{CAMERA_FOVY}"/>')
        # ドーム側面の小さなレンズ (6 方向のカメラ)
        dots.append(f'<geom name="sensor_{k}" type="sphere" size="0.005" '
                    f'pos="{0.8 * BOT_DOME_R * math.cos(th):.4f} {0.8 * BOT_DOME_R * math.sin(th):.4f} {CAMERA_Z - 0.01}" '
                    f'material="ghost_lens"/>')
    R, Hd = BOT_DOME_R, BOT_DOME_H
    return f"""
    <body name="alarmbot" pos="{bx} {by} 0">
        <geom type="cylinder" size="{R + 0.012} 0.003" pos="0 0 0.003" material="ghost"/>
        <geom type="ellipsoid" size="{R} {R} {Hd}" pos="0 0 0.004" material="ghost"/>
        {"".join(dots)}
        <body name="alarmbot_head" pos="0 0 {BOT_TOP_Z - 0.02}">
          <joint name="alarmbot_yaw" type="hinge" axis="0 0 1" damping="{BOT_DAMP}" armature="0.002"/>
          <geom type="ellipsoid" size="0.028 0.028 0.018" material="ghost"/>
          <geom name="bot_eye" type="ellipsoid" size="0.005 0.012 0.005" pos="0.026 0 0.005" material="ghost_lens"/>
        </body>
    </body>
    {"".join(cams)}"""


# ====================================================================== Turret
def _platform(p: float) -> str:
    """タレットを載せるコンクリートの高台 (高さ p [m])。背面にははしごを付ける."""
    if p <= 0:
        return ""
    rungs = "".join(
        f'<geom type="capsule" size="0.012" fromto="-0.42 -0.16 {z:.2f} -0.42 0.16 {z:.2f}" material="steel"/>'
        for z in [0.25 + 0.3 * k for k in range(int((p - 0.2) / 0.3))])
    grooves = "".join(
        f'<geom type="box" size="0.386 0.386 0.008" pos="0 0 {z:.2f}" material="concrete_dark"/>'
        for z in (p * 0.35, p * 0.7))
    return f"""
      <geom type="box" size="0.48 0.48 0.06" pos="0 0 0.06" material="concrete_dark"/>
      <geom type="box" size="0.38 0.38 {(p - 0.16) / 2:.3f}" pos="0 0 {0.12 + (p - 0.16) / 2:.3f}" material="concrete"/>
      {grooves}
      <geom type="box" size="0.46 0.46 0.04" pos="0 0 {p - 0.04:.3f}" material="concrete_dark"/>
      <geom type="capsule" size="0.016" fromto="-0.42 -0.16 0.02 -0.42 -0.16 {p:.2f}" material="steel"/>
      <geom type="capsule" size="0.016" fromto="-0.42 0.16 0.02 -0.42 0.16 {p:.2f}" material="steel"/>
      {rungs}"""


def _turret(i: int, t, platform_h: float = 0.0) -> str:
    """ロボットらしい三脚タレット。ニワトリらしさは「赤い小さなトサカ型フィン」「少しとがった
    スピーカー」「後ろの尾羽のようなアンテナ」でほんのり出す程度にしている。"""
    shell = "shell" if t.enabled else "disabled"
    return f"""
    <body name="turret_{i}" pos="{t.x} {t.y} 0" euler="0 0 {t.yaw_deg}">
      {_platform(platform_h)}
      <body name="turret_{i}_mount" pos="0 0 {platform_h}">
      {_tripod(0.30, 0.30, 0.024, "steel")}
      <geom type="cylinder" size="0.055 0.07" pos="0 0 0.31" material="graphite"/>
      <geom type="cylinder" size="0.09 0.018" pos="0 0 {PEDESTAL_H - 0.018}" material="metal"/>
      <body name="turret_{i}_pan" pos="0 0 {PEDESTAL_H}">
        <joint name="turret_{i}_pan" type="hinge" axis="0 0 1" damping="{PAN_DAMP}" armature="0.02"/>
        <!-- 旋回部: 角ばったコア + 白い装甲 -->
        <geom type="box" size="0.11 0.10 0.05" pos="-0.02 0 0.05" material="graphite"/>
        <geom type="box" size="0.10 0.012 0.045" pos="-0.02 0.11 0.06" material="{shell}"/>
        <geom type="box" size="0.10 0.012 0.045" pos="-0.02 -0.11 0.06" material="{shell}"/>
        <geom type="box" size="0.05 0.08 0.035" pos="-0.12 0 0.07" material="{shell}"/>
        <geom type="box" size="0.006 0.06 0.004" pos="-0.171 0 0.08" material="visor"/>
        <geom type="box" size="0.006 0.06 0.004" pos="-0.171 0 0.065" material="visor"/>
        <!-- 尾羽のように後ろへ傾いたアンテナ -->
        <geom type="capsule" size="0.007" fromto="-0.15 0.03 0.10 -0.24 0.05 0.24" material="graphite"/>
        <geom type="capsule" size="0.007" fromto="-0.15 -0.03 0.10 -0.22 -0.05 0.21" material="graphite"/>
        <!-- 首を支えるヨーク -->
        <geom type="box" size="0.035 0.012 0.075" pos="{NECK_X} 0.10 0.12" material="graphite"/>
        <geom type="box" size="0.035 0.012 0.075" pos="{NECK_X} -0.10 0.12" material="graphite"/>
        <body name="turret_{i}_head" pos="{NECK_X} 0 {NECK_Z}" gravcomp="1">
          <joint name="turret_{i}_tilt" type="hinge" axis="0 -1 0" range="-60 60" damping="{TILT_DAMP}" armature="0.01"/>
          <!-- 頭: 角ばった筐体 + 黒いバイザー + 単眼 -->
          <geom type="box" size="0.12 0.08 0.065" pos="0.0 0 0" material="{shell}"/>
          <geom type="box" size="0.04 0.07 0.05" pos="0.12 0 0.005" material="graphite"/>
          <geom type="box" size="0.01 0.06 0.022" pos="0.162 0 0.02" material="visor"/>
          <geom name="turret_{i}_eye" type="cylinder" size="0.016 0.004" pos="{LASER_START + 0.004} 0 0.02" zaxis="1 0 0" material="cyan_glow"/>
          <geom type="cylinder" size="0.03 0.012" pos="0 0.088 0" zaxis="0 1 0" material="graphite"/>
          <geom type="cylinder" size="0.03 0.012" pos="0 -0.088 0" zaxis="0 1 0" material="graphite"/>
          <!-- 少しとがったスピーカー (くちばしの名残) -->
          <geom type="box" size="0.035 0.04 0.016" pos="0.16 0 -0.032" material="steel"/>
          <geom type="ellipsoid" size="0.035 0.028 0.012" pos="0.195 0 -0.034" material="accent"/>
          <!-- てっぺんのトサカ型フィン: 普段は白、アラームボットが反応すると赤く光って点滅する -->
          <geom name="turret_{i}_comb0" type="box" size="0.026 0.008 0.034" pos="-0.04 0 0.092" euler="0 -20 0" material="crest"/>
          <geom name="turret_{i}_comb1" type="box" size="0.030 0.008 0.044" pos="0.005 0 0.100" euler="0 -12 0" material="crest"/>
          <geom name="turret_{i}_comb2" type="box" size="0.024 0.008 0.030" pos="0.05 0 0.088" euler="0 -5 0" material="crest"/>
          <light name="turret_{i}_light" pos="0 0 0.25" dir="0 0 -1" directional="false" castshadow="false"
                 diffuse="1 0.08 0.04" specular="0 0 0" attenuation="1 0 3" cutoff="85" exponent="1" active="false"/>
          <geom name="turret_{i}_laser" type="cylinder" size="0.006 1.5" pos="{LASER_START + 1.5} 0 0.02"
                euler="0 90 0" rgba="1 0.1 0.1 0" group="2" density="0"/>
        </body>
      </body>
      </body>
    </body>"""


# ====================================================================== Intruder
def _intruder(cfg: Config) -> str:
    sx, sy = cfg.intruder_start

    def arm(side: str, y: float) -> str:
        roll = 7 if y > 0 else -7   # 腕を少しだけ体から離す
        return f"""
        <body name="{side}_arm" pos="0 {y} 1.42" euler="{roll} 0 0">
          <joint name="{side}_shoulder" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.068" material="shirt"/>
          <geom type="capsule" size="0.056" fromto="0 0 0 0 0 -0.28" material="shirt"/>
          <body name="{side}_forearm" pos="0 0 -0.28">
            <joint name="{side}_elbow" type="hinge" axis="0 1 0"/>
            <geom type="capsule" size="0.046" fromto="0 0 0 0 0 -0.24" material="skin"/>
            <geom type="ellipsoid" size="0.035 0.025 0.07" pos="0 0 -0.30" material="skin"/>
          </body>
        </body>"""

    def leg(side: str, y: float) -> str:
        return f"""
        <body name="{side}_leg" pos="0 {y} 0.95">
          <joint name="{side}_hip" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.078" fromto="0 0 0 0 0 -0.45" material="pants"/>
          <body name="{side}_shin" pos="0 0 -0.45">
            <joint name="{side}_knee" type="hinge" axis="0 1 0"/>
            <geom type="capsule" size="0.062" fromto="0 0 0 0 0 -0.42" material="pants"/>
            <geom type="box" size="0.12 0.05 0.035" pos="0.05 0 -0.465" material="shoes"/>
          </body>
        </body>"""

    return f"""
    <body name="intruder" mocap="true" pos="{sx} {sy} 0">
      <geom type="ellipsoid" size="0.12 0.175 0.11" pos="0 0 0.98" material="pants"/>
      <geom type="ellipsoid" size="0.11 0.165 0.17" pos="0 0 1.12" material="shirt"/>
      <geom type="ellipsoid" size="0.13 0.20 0.18" pos="0 0 1.31" material="shirt"/>
      <geom type="capsule" size="0.07" fromto="0 -0.17 1.42 0 0.17 1.42" material="shirt"/>
      <geom type="capsule" size="0.052" fromto="0 0 1.46 0 0 1.57" material="skin"/>
      <geom type="ellipsoid" size="0.10 0.088 0.12" pos="0.005 0 1.67" material="skin"/>
      <geom type="ellipsoid" size="0.105 0.094 0.075" pos="-0.012 0 1.72" material="hair"/>
      <geom type="sphere" size="0.022" pos="0 0.088 1.66" material="skin"/>
      <geom type="sphere" size="0.022" pos="0 -0.088 1.66" material="skin"/>
      <geom type="sphere" size="0.012" pos="0.095 0.035 1.685" material="hair"/>
      <geom type="sphere" size="0.012" pos="0.095 -0.035 1.685" material="hair"/>
      <geom type="ellipsoid" size="0.02 0.014 0.025" pos="0.105 0 1.65" material="skin"/>
      {arm("l", 0.235)}{arm("r", -0.235)}{leg("l", 0.10)}{leg("r", -0.10)}
    </body>"""


# ====================================================================== 周りの建物など
def _environment() -> str:
    """背景に置く建物・コンテナ・木箱 (すべて基本図形の組み合わせ。侵入者の通り道と反応半径からは離してある)."""
    def windows(cx, y, z, xs, mat="window"):
        return "".join(f'<geom type="box" size="0.35 0.03 0.28" pos="{cx + dx} {y} {z}" material="{mat}"/>' for dx in xs)

    # 倉庫 (北西)
    wx, wy = -9.5, 9.5
    warehouse = f"""
    <geom type="box" size="3.0 2.2 1.8" pos="{wx} {wy} 1.8" material="wall_gray"/>
    <geom type="box" size="3.2 2.4 0.12" pos="{wx} {wy} 3.66" material="roof_gray"/>
    <geom type="box" size="1.2 0.03 1.3" pos="{wx + 0.6} {wy - 2.21} 1.3" material="door"/>
    {windows(wx, wy - 2.21, 2.7, (-2.2, -1.2))}"""
    # 小屋 (北東、切妻屋根)
    hx, hy = 8.5, 11.0
    house = f"""
    <geom type="box" size="2.0 1.6 1.3" pos="{hx} {hy} 1.3" material="wall"/>
    <geom type="box" size="2.25 1.0 0.07" pos="{hx} {hy + 0.87} 2.98" euler="-28 0 0" material="roof"/>
    <geom type="box" size="2.25 1.0 0.07" pos="{hx} {hy - 0.87} 2.98" euler="28 0 0" material="roof"/>
    <geom type="box" size="0.45 0.03 0.95" pos="{hx - 0.9} {hy - 1.61} 0.95" material="wood_dark"/>
    {windows(hx, hy - 1.61, 1.5, (0.5, 1.4))}"""
    # コンテナ (東)
    cx, cy = 12.5, 1.5
    ribs = "".join(f'<geom type="box" size="1.22 0.03 1.25" pos="{cx} {cy + dy:.2f} 1.3" material="container"/>'
                   for dy in [-2.7 + 0.6 * k for k in range(10)])
    container = f"""
    <geom type="box" size="1.2 3.0 1.3" pos="{cx} {cy} 1.3" material="container"/>
    {ribs}"""
    # 木箱とドラム缶 (反応半径の外に点在)
    crates = "".join(
        f'<geom type="box" size="{a} {a} {a}" pos="{x} {y} {a}" euler="0 0 {r}" material="wood"/>'
        f'<geom type="box" size="{a + 0.005} {a * 0.12} {a + 0.005}" pos="{x} {y} {a}" euler="0 0 {r}" material="wood_dark"/>'
        for x, y, a, r in [(-5.0, 4.6, 0.35, 10), (-5.7, 4.2, 0.3, -15), (-5.2, 4.3, 0.22, 5),
                           (6.6, 7.0, 0.3, 20), (-6.5, -6.5, 0.35, -8)])
    barrels = "".join(f'<geom type="cylinder" size="0.3 0.45" pos="{x} {y} 0.45" material="{m}"/>'
                      for x, y, m in [(7.4, 7.3, "container"), (7.0, 7.9, "roof"), (-7.3, -6.0, "container")])
    return warehouse + house + container + crates + barrels


# ====================================================================== 全体
def build_xml(cfg: Config) -> str:
    bx, by = cfg.bot_xy
    rec = cfg.record
    offw, offh = int(rec.get("width", 1920)), int(rec.get("height", 1080))
    turrets = "".join(_turret(i, t, cfg.platform_height) for i, t in enumerate(cfg.turrets))
    actuators = [f'<position name="alarmbot_yaw_act" joint="alarmbot_yaw" kp="{BOT_KP}" kv="{BOT_KV}"/>']
    for i, t in enumerate(cfg.turrets):
        actuators.append(f'<position name="turret_{i}_pan_act" joint="turret_{i}_pan" kp="{PAN_KP}" kv="{PAN_KV}"/>')
        actuators.append(f'<position name="turret_{i}_tilt_act" joint="turret_{i}_tilt" kp="{TILT_KP}" kv="{TILT_KV}"/>')

    return f"""<mujoco model="alarmbot_chicken_turret">
  <compiler angle="degree"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="{max(offw, 1280)}" offheight="{max(offh, 720)}"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
    <map znear="0.005"/>
  </visual>
  <default>
    <geom contype="0" conaffinity="0" density="400"/>
  </default>
  <asset>{MATERIALS}{ANIMAL_MATERIALS}
  </asset>
  <worldbody>
    <light name="sun" pos="4 -3 9" dir="-0.4 0.3 -1" directional="true" diffuse="0.65 0.65 0.6" castshadow="true"/>
    <geom name="floor" type="plane" size="15 15 0.1" material="ground" contype="1" conaffinity="1"/>
    <!-- 可視化: 反応半径 (塗り + 外周)、解除半径 (破線)、タレット設置可能範囲 (破線・青) -->
    <geom name="radius_disk" type="cylinder" size="{cfg.radius} 0.002" pos="{bx} {by} 0.004" rgba="0.1 0.9 0.2 0.04" group="2"/>
      {_ring("ring", bx, by, cfg.radius, "0.1 0.9 0.2 0.9", 0.018)}
      {_ring("release", bx, by, cfg.radius + cfg.release_margin, "1 1 1 0.35", 0.008, dashed=True)}
      {_ring("place", bx, by, cfg.max_turret_distance, "0.2 0.5 1.0 0.7", 0.008, dashed=True) if math.isfinite(cfg.max_turret_distance) else ""}
    {_environment()}
    {_alarmbot(cfg)}
    {turrets}
    {_intruder(cfg)}
    {"".join(animal_xml(i, a) for i, a in enumerate(cfg.animals))}
  </worldbody>
  <actuator>
    {"".join(actuators)}
  </actuator>
</mujoco>"""
