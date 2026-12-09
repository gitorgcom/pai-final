# SPDX-License-Identifier: AGPL-3.0-or-later
"""設定ファイル (config.toml) の読み込みと検証."""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TurretCfg:
    name: str
    x: float
    y: float
    yaw_deg: float
    enabled: bool = True          # 設置範囲外なら False
    dist_to_bot: float = 0.0


@dataclass
class Waypoint:
    x: float
    y: float
    speed: float
    wait: float


@dataclass
class AnimalCfg:
    kind: str                      # "dog" (犬) または "cat" (猫)
    color: str                     # 毛の色の material 名
    speed: float                   # 歩く速さ [m/s]
    waypoints: list[tuple[float, float]]   # この順に繰り返し歩く


@dataclass
class Config:
    raw: dict
    radius: float
    release_margin: float
    lost_timeout: float
    approach_margin: float
    bot_xy: tuple[float, float]
    max_turret_distance: float
    turrets: list[TurretCfg]
    max_pan_speed: float      # rad/s
    max_tilt_speed: float     # rad/s
    aim_height: float
    platform_height: float    # タレットを載せる高台の高さ [m]
    scan_range: float         # rad
    scan_steps: int
    scan_hold: float
    det: dict
    speech: dict
    intruder_start: tuple[float, float]
    intruder_loop: bool
    waypoints: list[Waypoint]
    record: dict
    animals: list[AnimalCfg] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    a = raw["alarm"]
    bot = raw["alarmbot"]
    bot_xy = (float(bot.get("x", 0.0)), float(bot.get("y", 0.0)))
    max_d = float(raw.get("placement", {}).get("max_turret_distance", 0.0))
    if max_d <= 0:                      # 0 または省略: 距離の上限なし (どこに置いたタレットも起動する)
        max_d = math.inf

    warnings: list[str] = []
    turrets: list[TurretCfg] = []
    for t in raw.get("turrets", []):
        x, y = float(t["x"]), float(t["y"])
        # 向きの指定が無ければ アラームボットの方向を首振りの中心にする
        default_yaw = math.degrees(math.atan2(bot_xy[1] - y, bot_xy[0] - x))
        tc = TurretCfg(name=t["name"], x=x, y=y, yaw_deg=float(t.get("yaw_deg", default_yaw)))
        tc.dist_to_bot = math.hypot(tc.x - bot_xy[0], tc.y - bot_xy[1])
        # 距離の上限を決めた場合は、それより遠くに置いたタレットは起動しない (上限なしなら常に起動する)
        if tc.dist_to_bot > max_d:
            tc.enabled = False
            warnings.append(
                f"{tc.name} はアラームボットから {tc.dist_to_bot:.2f} m (> {max_d:.2f} m) "
                f"の位置にあるため設置範囲外です。このタレットは起動しません。")
        turrets.append(tc)

    if float(a["radius"]) <= 0:
        raise ValueError("alarm.radius は正の値にしてください")

    tr = raw["turret"]
    intr = raw["intruder"]
    wps = [Waypoint(float(w["x"]), float(w["y"]), float(w["speed"]), float(w.get("wait", 0.0)))
           for w in intr["waypoints"]]

    animals = []
    for an in raw.get("animals", []):
        if an["kind"] not in ("dog", "cat"):
            raise ValueError(f"animals.kind は dog か cat にしてください: {an['kind']}")
        animals.append(AnimalCfg(an["kind"], an.get("color", "fur_brown" if an["kind"] == "dog" else "fur_gray"),
                                 float(an.get("speed", 0.6)), [(float(x), float(y)) for x, y in an["waypoints"]]))

    return Config(
        raw=raw,
        radius=float(a["radius"]),
        release_margin=float(a.get("release_margin", 0.5)),
        lost_timeout=float(a.get("lost_timeout", 1.5)),
        approach_margin=float(a.get("approach_margin", 2.0)),
        bot_xy=bot_xy,
        max_turret_distance=max_d,
        turrets=turrets,
        max_pan_speed=math.radians(float(tr.get("max_pan_speed_deg", 160))),
        max_tilt_speed=math.radians(float(tr.get("max_tilt_speed_deg", 90))),
        aim_height=float(tr.get("aim_height", 1.35)),
        platform_height=float(tr.get("platform_height", 0.0)),
        scan_range=math.radians(float(tr.get("scan_range_deg", 180))),
        scan_steps=max(1, int(tr.get("scan_steps", 5))),
        scan_hold=float(tr.get("scan_hold", 0.9)),
        det=raw["detection"],
        speech=raw["speech"],
        intruder_start=(float(intr["start"][0]), float(intr["start"][1])),
        intruder_loop=bool(intr.get("loop", True)),
        waypoints=wps,
        record=raw.get("record", {}),
        animals=animals,
        warnings=warnings,
    )
