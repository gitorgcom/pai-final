# SPDX-License-Identifier: AGPL-3.0-or-later
"""シミュレーション本体: 物理・検出・警報・タレット制御・見た目の更新をまとめる."""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from .alarm import AlarmLogic, AlarmState, TargetTracker
from .animals import AnimalHerd
from .config import Config
from .detector import CAT, DOG, CameraRig, PersonDetection, PersonDetector, localize
from .intruder import IntruderAnimator
from .kinematics import SlewLimiter, TurretGeometry, aim_error_deg, wrap_angle
from .scene import (LASER_START, NECK_Z, PAN_DAMP, PAN_KP, PAN_KV, PEDESTAL_H, RING_SEGMENTS, TILT_DAMP,
                    TILT_KP, TILT_KV, build_xml)
from .speech import SpeechScheduler, build_voices

SCAN_SPEED = math.radians(110)   # 首振り時の角速度 [rad/s] (追従時は max_pan_speed)
CYAN = [0.15, 0.85, 1.0, 1]
GREEN_RING = np.array([0.1, 0.9, 0.2, 0.9])


class Turret:
    def __init__(self, model, idx: int, cfg_t, max_pan, max_tilt, scan_range, scan_steps, scan_hold,
                 platform_h: float = 0.0):
        self.idx = idx
        self.cfg = cfg_t
        self.name = cfg_t.name
        self.enabled = cfg_t.enabled
        # チルト軸の高さ = 高台 + 三脚 (PEDESTAL_H) + 首 (NECK_Z)
        self.platform_h = platform_h
        self.geom = TurretGeometry(cfg_t.x, cfg_t.y, math.radians(cfg_t.yaw_deg),
                                   pivot_h=platform_h + PEDESTAL_H + NECK_Z)
        self.pan_j = model.joint(f"turret_{idx}_pan").id
        self.tilt_j = model.joint(f"turret_{idx}_tilt").id
        self.pan_q = model.jnt_qposadr[self.pan_j]
        self.tilt_q = model.jnt_qposadr[self.tilt_j]
        self.pan_a = model.actuator(f"turret_{idx}_pan_act").id
        self.tilt_a = model.actuator(f"turret_{idx}_tilt_act").id
        self.laser = model.geom(f"turret_{idx}_laser").id
        self.combs = [model.geom(f"turret_{idx}_{n}").id for n in ("comb0", "comb1", "comb2")]
        self.pan_ref = SlewLimiter(0.0, max_pan, wrap=True)
        self.tilt_ref = SlewLimiter(0.0, max_tilt, wrap=False)
        self.eye = model.geom(f"turret_{idx}_eye").id
        self.light = model.light(f"turret_{idx}_light").id
        self.crest_mat = model.geom_matid[self.combs[0]]
        self.aim_err = float("nan")
        self.tracking = False
        # 待機中の首振り: 中心から ±range/2 を steps 段階で往復 (例: -90, -45, 0, 45, 90 度)
        n = scan_steps
        self.scan_angles = ([0.0] if n == 1 else
                            [-scan_range / 2 + scan_range * k / (n - 1) for k in range(n)])
        self.scan_i = n // 2
        self.scan_dir = 1
        self.scan_hold = scan_hold
        self.hold_left = scan_hold

    def next_scan_goal(self, dt: float) -> float:
        goal = self.scan_angles[self.scan_i]
        if abs(wrap_angle(self.pan_ref.ref - goal)) < 1e-4:     # その段階の角度に到着
            self.hold_left -= dt
            if self.hold_left <= 0 and len(self.scan_angles) > 1:
                if not 0 <= self.scan_i + self.scan_dir < len(self.scan_angles):
                    self.scan_dir *= -1                           # 端まで来たら折り返す
                self.scan_i += self.scan_dir
                self.hold_left = self.scan_hold
        return self.scan_angles[self.scan_i]

    def resume_scan(self):
        # 追従をやめたら、今向いている角度に一番近い段階から首振りを再開
        cur = wrap_angle(self.pan_ref.ref)
        self.scan_i = int(np.argmin([abs(wrap_angle(cur - a)) for a in self.scan_angles]))
        self.hold_left = self.scan_hold


class AlarmSim:
    def __init__(self, cfg: Config, root: Path, det_size: int | None = None):
        self.cfg = cfg
        self.root = root
        self.model = mujoco.MjModel.from_xml_string(build_xml(cfg))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.dt = m.opt.timestep

        self.turrets = [Turret(m, i, t, cfg.max_pan_speed, cfg.max_tilt_speed,
                               cfg.scan_range, cfg.scan_steps, cfg.scan_hold, cfg.platform_height)
                        for i, t in enumerate(cfg.turrets)]
        # アラームボットの頭 (目) は侵入者の方を向く
        self.bot_a = m.actuator("alarmbot_yaw_act").id
        self.bot_ref = SlewLimiter(0.0, math.radians(300), wrap=True)
        self.active_ids = [t.idx for t in self.turrets if t.enabled]

        size = det_size or int(cfg.det.get("image_size", 320))
        self.rig = CameraRig(m, self.data, size, cfg.bot_xy)
        self.use_gt = bool(cfg.det.get("use_ground_truth", False))
        self.detector = None
        if not self.use_gt:
            mp = Path(cfg.det.get("model", "models/yolo11n.pt"))
            if not mp.is_absolute():
                mp = root / mp
            mp.parent.mkdir(parents=True, exist_ok=True)
            self.detector = PersonDetector(str(mp), float(cfg.det.get("conf", 0.3)),
                                           int(cfg.det.get("imgsz", 320)))
        self.det_interval = float(cfg.det.get("interval", 0.2))

        self.alarm = AlarmLogic(cfg.radius, cfg.release_margin, cfg.lost_timeout)
        self.tracker = TargetTracker(reset_after=cfg.lost_timeout)
        self.intruder = IntruderAnimator(m, cfg.intruder_start, cfg.waypoints,
                                         cfg.intruder_loop, cfg.bot_xy)
        self.animals = AnimalHerd(m, cfg.animals)     # 人ではない犬と猫
        self.voices = build_voices(cfg.speech, len(self.turrets), root / "assets", root)
        self.speech = SpeechScheduler(self.voices, self.active_ids, float(cfg.speech.get("gap", 0.25)))

        # 見た目を変える geom の id
        self.disk = m.geom("radius_disk").id
        self.rings = [m.geom(f"ring_{i}").id for i in range(RING_SEGMENTS)]

        self.last_det_t = -1e9
        self.last_rgbs: list[np.ndarray] | None = None
        self.last_boxes: list | None = None
        self.last_dets: list[PersonDetection] = []
        self.last_rejected: dict = {}              # 除外した人の枠と理由 (画面表示用)
        # 評価用の記録 (レポートの数値に使う)
        self.log_det: list[tuple[float, float, float]] = []    # (時刻, 推定距離, 真の距離)
        self.log_aim: list[float] = []                           # 追従中の照準誤差 [deg]
        self.log_in_range = [0, 0]                               # 範囲内での [検出回数, 撮影回数]
        self.log_latency: list[float] = []                       # 撮影 → 結果反映 までの遅れ [s]
        # 犬・猫についての記録: 人と誤検出した回数、YOLO が犬・猫と認識した回数
        self.log_false_person = 0          # 侵入者から 1 m 以上離れた場所の「人」の検出 (誤検出)
        self.log_false_person_animal = 0   # そのうち、犬・猫のそばだったもの
        self.log_animal_seen = {DOG: 0, CAT: 0}   # YOLO が犬・猫と認識した枠の数
        self.log_animal_in_range = 0       # 反応半径の中に犬・猫がいた撮影の回数
        self._cap_truth: dict[float, tuple] = {}
        self.intruder.apply(self.data)
        self.animals.apply(self.data)
        mujoco.mj_forward(m, self.data)

    # ------------------------------------------------------------------ 時刻
    @property
    def t(self) -> float:
        return float(self.data.time)

    def true_xy(self) -> np.ndarray:
        return self.intruder.pos.copy()

    def true_dist(self) -> float:
        return float(np.linalg.norm(self.intruder.pos - np.asarray(self.cfg.bot_xy)))

    # ------------------------------------------------------------------ 検出
    def detection_due(self) -> bool:
        return self.t - self.last_det_t >= self.det_interval

    def capture(self, renderer: mujoco.Renderer):
        """検出カメラの画像を撮る (メインスレッドで呼ぶ)."""
        self.last_det_t = self.t
        self._cap_truth[self.t] = (self.true_xy(), self.true_dist(), self.animals.positions())   # 評価用: 撮影時点の真値
        return self.t, *self.rig.render(renderer, self.data)

    def run_detector(self, rgbs):
        return self.detector.detect(rgbs)

    def apply_detection(self, t_cap: float, rgbs, depths, boxes):
        rejected: dict = {}
        dets = localize(self.rig, boxes, depths, ignore_xy=[(t.cfg.x, t.cfg.y) for t in self.turrets],
                        rejected=rejected)
        self.last_rgbs, self.last_boxes, self.last_dets, self.last_rejected = rgbs, boxes, dets, rejected
        for cam_boxes in boxes:
            for *_, cls in cam_boxes:
                if cls in self.log_animal_seen:
                    self.log_animal_seen[cls] += 1
        self._measure(t_cap, dets)

    def ground_truth_measure(self):
        self.last_det_t = self.t
        xy = self.true_xy()
        d = PersonDetection(-1, 1.0, (0, 0, 0, 0), xy, self.true_dist())
        self.last_dets = [d]
        self._measure(self.t, [d])

    def _measure(self, t: float, dets: list[PersonDetection]):
        true_xy, true_d, animal_xy = self._cap_truth.pop(t, (self.true_xy(), self.true_dist(), self.animals.positions()))
        self.log_latency.append(self.t - t)
        bot = np.asarray(self.cfg.bot_xy)
        if any(np.linalg.norm(a - bot) <= self.cfg.radius for a in animal_xy):
            self.log_animal_in_range += 1
        for det in dets:                                # 侵入者以外の場所を「人」と判定していないか
            if np.linalg.norm(det.world_xy - true_xy) > 1.0:
                self.log_false_person += 1
                if any(np.linalg.norm(det.world_xy - a) < 0.8 for a in animal_xy):
                    self.log_false_person_animal += 1
        # 評価では、侵入者から 1 m 以内の検出だけを「侵入者を検出できた」とみなす (犬・猫のそばの誤検出は数えない)
        hits = [d for d in dets if np.linalg.norm(d.world_xy - true_xy) <= 1.0]
        if true_d <= self.cfg.radius + self.cfg.release_margin:
            self.log_in_range[1] += 1
            self.log_in_range[0] += bool(hits)
        if hits:
            near = min(hits, key=lambda d: np.linalg.norm(d.world_xy - true_xy))
            self.log_det.append((t, near.dist, true_d))
        if dets:
            near = min(dets, key=lambda d: d.dist)   # 複数いる場合は最も近い人物を狙う
            self.tracker.update(t, near.world_xy)
            self.alarm.measure(t, near.dist)
        else:
            self.alarm.measure(t, None)

    def detect_sync(self, renderer: mujoco.Renderer):
        """record モード用: 撮影 → 推論 → 反映 を同期的に行う."""
        if self.use_gt:
            self.ground_truth_measure()
            return
        t, rgbs, depths = self.capture(renderer)
        boxes = self.run_detector(rgbs)
        self.apply_detection(t, rgbs, depths, boxes)

    # ------------------------------------------------------------------ 制御
    def step(self):
        d = self.data
        self.intruder.step(self.dt)
        self.intruder.apply(d)
        self.animals.step(self.dt)
        self.animals.apply(d)
        self.alarm.tick(self.t)
        alert = self.alarm.state == AlarmState.ALERT
        self.speech.update(self.t, alert)
        target_xy = self.tracker.predict(self.t) if alert else None
        for tr in self.turrets:
            self._control_turret(tr, target_xy)
        # アラームボットの目: 警報中は侵入者へ、待機中はゆっくり見回す
        if target_xy is not None:
            bx, by = self.cfg.bot_xy
            bot_goal = math.atan2(target_xy[1] - by, target_xy[0] - bx)
        else:
            bot_goal = math.radians(35) * math.sin(2 * math.pi * self.t / 9.0)
        d.ctrl[self.bot_a] = self.bot_ref.step(bot_goal, self.dt)
        mujoco.mj_step(self.model, d)

    def _control_turret(self, tr: Turret, target_xy):
        if tr.enabled and target_xy is not None:
            target = np.array([target_xy[0], target_xy[1], self.cfg.aim_height])
            pan, tilt = tr.geom.inverse_kinematics(target)         # 逆運動学
            tr.tracking = True
            tr.pan_ref.max_speed = self.cfg.max_pan_speed
        else:
            if tr.tracking:
                tr.resume_scan()
            tr.tracking = False
            pan, tilt = (tr.next_scan_goal(self.dt), 0.12) if tr.enabled else (0.0, -0.3)
            tr.pan_ref.max_speed = SCAN_SPEED
        prev_pan, prev_tilt = tr.pan_ref.ref, tr.tilt_ref.ref
        pan_ref = tr.pan_ref.step(pan, self.dt)
        tilt_ref = tr.tilt_ref.step(tilt, self.dt)
        # 速度フィードフォワード: 位置 PD は「動いている目標」に対して
        # (kv + 粘性) / kp × 角速度 だけ遅れるので、その分だけ先の角度を指令する
        pan_ff = (PAN_KV + PAN_DAMP) / PAN_KP * (pan_ref - prev_pan) / self.dt
        tilt_ff = (TILT_KV + TILT_DAMP) / TILT_KP * (tilt_ref - prev_tilt) / self.dt
        # 発話中は頭を小刻みに上下させる (ニワトリっぽく)
        if self.speech.speaking == tr.idx:
            tilt_ref_cmd = tilt_ref + 0.12 * math.sin(2 * math.pi * 6 * (self.t - self.speech.speak_start))
        else:
            tilt_ref_cmd = tilt_ref
        self.data.ctrl[tr.pan_a] = pan_ref + pan_ff
        self.data.ctrl[tr.tilt_a] = tilt_ref_cmd + tilt_ff

    # ------------------------------------------------------------------ 計測・可視化
    def update_visuals(self):
        m, d, t = self.model, self.data, self.t
        alert = self.alarm.state == AlarmState.ALERT
        # 人を検知しているが、まだ反応半径の外 (字幕用。アラームボット自体は光らない)
        near = (not alert and self.alarm.last_dist is not None
                and t - self.alarm.last_seen < 0.6
                and self.alarm.last_dist <= self.cfg.radius + self.cfg.approach_margin)
        self.glow_state = "ALERT" if alert else ("APPROACH" if near else "OFF")
        # 地面の円は説明用の補助線 (色は変えない)。目立つ赤はタレットのてっぺんだけにする
        m.geom_rgba[self.rings] = GREEN_RING
        m.geom_rgba[self.disk] = [0, 0, 0, 0]

        true_chest = self.intruder.chest_point(self.cfg.aim_height)
        for tr in self.turrets:
            pan = float(d.qpos[tr.pan_q])
            tilt = float(d.qpos[tr.tilt_q])
            pivot, direction = tr.geom.forward_kinematics(pan, tilt)  # 順運動学
            tr.aim_err = aim_error_deg(pivot, direction, true_chest) if tr.tracking else float("nan")
            if (tr.tracking and self.t - self.alarm.alert_started > 1.0     # 振り向き終わった後の誤差
                    and self.speech.speaking != tr.idx):                      # (発話中のうなずきは除く)
                self.log_aim.append(tr.aim_err)
            # レーザー照準線: 侵入者までの長さに合わせる
            if tr.tracking:
                L = max(0.2, float(np.linalg.norm(true_chest - pivot)) - LASER_START)
                m.geom_size[tr.laser][1] = L / 2
                m.geom_pos[tr.laser][0] = LASER_START + L / 2
                m.geom_rgba[tr.laser] = [0.4, 0.9, 1.0, 0.35]
            else:
                m.geom_rgba[tr.laser] = [0.4, 0.9, 1.0, 0]
            m.geom_rgba[tr.eye] = CYAN
            # てっぺん (トサカ) だけを赤く光らせる: 反応中は 1 秒に 3 回点滅し、点灯時は自ら光って周りも赤く照らす
            if alert and tr.enabled:
                on = int(t * 6) % 2 == 0
                crest = [1.0, 0.08, 0.04, 1] if on else [0.40, 0.02, 0.02, 1]
                m.mat_emission[tr.crest_mat] = 1.0 if on else 0.15
                m.light_active[tr.light] = 1 if on else 0
            else:
                crest = [0.88, 0.88, 0.86, 1]
                m.mat_emission[tr.crest_mat] = 0.0
                m.light_active[tr.light] = 0
            for g in tr.combs:
                m.geom_rgba[g] = crest

    def summary(self) -> list[str]:
        out = []
        if self.log_det:
            e = np.array([abs(a - b) for _, a, b in self.log_det])
            out.append(f"距離推定の誤差: 平均 {e.mean():.3f} m / 最大 {e.max():.3f} m  (検出 {len(e)} 回)")
        n_ok, n_all = self.log_in_range
        if n_all:
            out.append(f"範囲付近での検出率: {n_ok}/{n_all} = {100 * n_ok / n_all:.1f} %")
        if self.log_aim:
            a = np.array(self.log_aim)
            out.append(f"照準誤差 (追従中): 平均 {a.mean():.2f}° / 95%点 {np.percentile(a, 95):.2f}°")
        if self.log_latency and max(self.log_latency) > 0:
            out.append(f"検出の遅れ: 平均 {np.mean(self.log_latency) * 1000:.0f} ms  "
                       f"(検出 {len(self.log_latency)} 回 / {self.t:.1f} s)")
        if not self.use_gt:
            out.append(f"犬・猫: 反応半径の中にいた撮影 {self.log_animal_in_range} 回 / YOLO が認識した枠 "
                       f"犬 {self.log_animal_seen[DOG]}・猫 {self.log_animal_seen[CAT]} / "
                       f"人と誤検出 {self.log_false_person_animal} 回 (侵入者以外を人と判定した回数 {self.log_false_person})")
        out.append("発話回数: " + ", ".join(f"{t.name} x{self.speech.count[t.idx]}" for t in self.turrets))
        return out

    def status(self) -> dict:
        est = self.last_dets
        near = min(est, key=lambda x: x.dist) if est else None
        return {
            "t": self.t,
            "state": self.alarm.state.value,
            "radius": self.cfg.radius,
            "release": self.alarm.release,
            "est_dist": near.dist if near else None,
            "est_xy": near.world_xy if near else None,
            "conf": near.conf if near else None,
            "true_dist": self.true_dist(),
            "true_xy": self.true_xy(),
            "n_persons": len(est),
            "speaking": self.speech.speaking,
            "mode": "GROUND TRUTH" if self.use_gt else "YOLO11n + depth",
        }
