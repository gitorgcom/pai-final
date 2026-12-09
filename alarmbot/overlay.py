# SPDX-License-Identifier: AGPL-3.0-or-later
"""動画・ダッシュボード用の描画 (メインビュー上の文字、検出カメラ一覧、上から見たマップ)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .alarm import AlarmState
from .detector import CLASS_NAMES, PERSON
from .scene import BOT_CENTER_Z

FONT_CANDIDATES = [
    "C:/Windows/Fonts/meiryob.ttc", "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/YuGothB.ttc", "C:/Windows/Fonts/msgothic.ttc",
]

RED = (235, 50, 40)
GREEN = (60, 220, 90)
WHITE = (240, 240, 240)
GRAY = (160, 160, 160)
YELLOW = (250, 205, 40)
CYAN = (90, 200, 255)
ANIMAL = (255, 190, 90)      # 犬・猫の表示色


class Fonts:
    def __init__(self):
        self.path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
        self.cache: dict[int, ImageFont.ImageFont] = {}

    def get(self, size: int):
        if size not in self.cache:
            self.cache[size] = (ImageFont.truetype(self.path, size) if self.path
                                else ImageFont.load_default())
        return self.cache[size]


def _state_panel_width() -> int:
    """左上の状態パネルの幅 [px]: 中の文字がいちばん長くなる場合に合わせ、右に余白が空きすぎないようにする."""
    f = Fonts()
    worst = [(38, "警報中 ALERT", 100), (22, "検出器: YOLO11n + depth", 16),
             (22, "推定距離: 10.00 m   (真値 10.00 m)", 16), (22, "反応半径: 3.00 m  /  解除: 3.50 m", 16),
             (20, "タレット [首振り 5/5]  発話 x99", 16), (19, "  pan -180.0°   tilt -60.0°   照準誤差 99.9°", 16)]
    return int(max(x + f.get(size).getlength(text) for size, text, x in worst)) + 18


STATE_W = _state_panel_width()
# タレットのアップ映像の大きさと位置 [px]: 左上の状態パネルのすぐ右 (大きさは以前の 520x340 の 2/3)
INSET_W, INSET_H = 348, 228
INSET_X, INSET_Y = 20 + STATE_W + 14, 20


def _overlap(a, b) -> bool:
    """2 つの長方形 (x0, y0, x1, y1) が重なるか."""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


class Canvas:
    """RGB 画像 (numpy) に図形は OpenCV、文字は PIL (日本語対応) で描く."""

    def __init__(self, img: np.ndarray, fonts: Fonts):
        self.img = img
        self.fonts = fonts
        self.texts = []

    def text(self, xy, s, size=20, color=WHITE, anchor="la", stroke=2):
        self.texts.append((xy, s, size, color, anchor, stroke))

    def box(self, x0, y0, x1, y1, color=(0, 0, 0), alpha=0.55):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(self.img.shape[1], int(x1)), min(self.img.shape[0], int(y1))
        if x1 <= x0 or y1 <= y0:
            return
        roi = self.img[y0:y1, x0:x1].astype(np.float32)
        roi = roi * (1 - alpha) + np.array(color, np.float32) * alpha
        self.img[y0:y1, x0:x1] = roi.astype(np.uint8)

    def finish(self) -> np.ndarray:
        if not self.texts:
            return self.img
        pil = Image.fromarray(self.img)
        dr = ImageDraw.Draw(pil)
        for xy, s, size, color, anchor, stroke in self.texts:
            dr.text(xy, s, font=self.fonts.get(size), fill=color, anchor=anchor,
                    stroke_width=stroke, stroke_fill=(0, 0, 0))
        self.img = np.asarray(pil).copy()
        self.texts = []
        return self.img


# ---------------------------------------------------------------------- 3D → 2D 投影
def free_camera(lookat, distance, azimuth, elevation) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def _cam_frame(cam: mujoco.MjvCamera):
    """自由視点カメラの位置と (前, 右, 上) ベクトル."""
    az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = np.array(cam.lookat) - cam.distance * fwd
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return pos, fwd, right, up


def floor_point(cam: mujoco.MjvCamera, fovy_deg: float, w: int, h: int, u: float, v: float):
    """画面上の点 (u, v) を通る視線と地面 (z = 0) の交点. クリック位置 → 地面の座標."""
    pos, fwd, right, up = _cam_frame(cam)
    f = (h / 2) / math.tan(math.radians(fovy_deg) / 2)
    ray = fwd + ((u - w / 2) / f) * right - ((v - h / 2) / f) * up
    if ray[2] >= -1e-6:
        return None                     # 空をクリックした
    s = -pos[2] / ray[2]
    return (pos + s * ray)[:2]


def project(cam: mujoco.MjvCamera, fovy_deg: float, w: int, h: int, p) -> tuple[float, float] | None:
    """自由視点カメラから見た 3D 点 p の画素座標 (ピンホールモデル)."""
    pos, fwd, right, up = _cam_frame(cam)
    v = np.asarray(p, float) - pos
    z = float(v @ fwd)
    if z <= 0.05:
        return None
    f = (h / 2) / math.tan(math.radians(fovy_deg) / 2)
    return w / 2 + f * float(v @ right) / z, h / 2 - f * float(v @ up) / z


# ---------------------------------------------------------------------- メインビュー
def draw_main_overlay(cv: Canvas, sim, cam, fovy, hint: str | None = None, speed: float = 1.0):
    h, w = cv.img.shape[:2]
    st = sim.status()
    alert = st["state"] == AlarmState.ALERT.value

    # ---- 3D ラベル
    def label3d(p, s, color=WHITE, size=20):
        uv = project(cam, fovy, w, h, p)
        if uv:
            cv.text(uv, s, size=size, color=color, anchor="mb")

    bx, by = sim.cfg.bot_xy
    label3d((bx, by, BOT_CENTER_Z + 0.30), "アラームボット", (225, 225, 225), 18)
    for tr in sim.turrets:
        name = tr.name if tr.enabled else f"{tr.name} (範囲外)"
        uv = project(cam, fovy, w, h, (tr.cfg.x, tr.cfg.y, 0.0))     # 名前は足元に表示
        if uv:
            cv.text((uv[0], uv[1] + 8), name, size=18, color=WHITE if tr.enabled else GRAY, anchor="mt")
        if sim.speech.speaking == tr.idx:
            head = project(cam, fovy, w, h, (tr.cfg.x, tr.cfg.y, tr.platform_h + 0.80))
            uv = project(cam, fovy, w, h, (tr.cfg.x, tr.cfg.y, tr.platform_h + 1.55))
            panels = [(20, 20, 20 + STATE_W, 20 + 176 + 64 * len(sim.turrets)),   # 左上の状態パネル
                      (INSET_X, INSET_Y, INSET_X + INSET_W, INSET_Y + INSET_H)]  # タレットのアップ映像
            if uv and head and uv[1] - 44 > 50 and not any(
                    _overlap((uv[0] - 112, uv[1] - 44, uv[0] + 112, uv[1] - 4), r) for r in panels):
                x, y = uv
                pts = np.array([[x - 10, y - 4], [x + 10, y - 4], [head[0], head[1] - 26]], np.int32)
                cv2.fillPoly(cv.img, [pts], (255, 255, 255))           # 吹き出しのしっぽ
                cv.box(x - 112, y - 44, x + 112, y - 4, (255, 255, 255), 1.0)
                cv.text((x, y - 13), "You should run!", size=24, color=(200, 20, 20), anchor="mb", stroke=0)
    for (ax, ay), kind in zip(sim.animals.positions(), sim.animals.kinds()):   # 犬・猫の名前
        label3d((ax, ay, 0.85 if kind == "dog" else 0.55), "犬" if kind == "dog" else "猫", ANIMAL, 16)
    ip = sim.intruder.pos
    tag = f"侵入者  推定 {st['est_dist']:.2f} m" if st["est_dist"] is not None else "侵入者"
    label3d((ip[0], ip[1], 2.05), tag, CYAN if not alert else RED, 20)
    g = sim.intruder.manual_goal
    if g is not None:                    # クリックした移動先
        uv = project(cam, fovy, w, h, (g[0], g[1], 0.0))
        if uv:
            c = (int(uv[0]), int(uv[1]))
            cv2.ellipse(cv.img, c, (16, 7), 0, 0, 360, (255, 230, 60), 2, cv2.LINE_AA)
            cv2.drawMarker(cv.img, c, (255, 230, 60), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)

    # ---- 左上: 状態パネル
    x0, y0 = 20, 20
    cv.box(x0, y0, x0 + STATE_W, y0 + 176 + 64 * len(sim.turrets))
    cv.text((x0 + 16, y0 + 12), "STATE", size=20, color=GRAY)
    cv.text((x0 + 100, y0 + 2), "警報中 ALERT" if alert else "監視中 IDLE",
            size=38, color=RED if alert else GREEN)
    est = f"{st['est_dist']:.2f} m" if st["est_dist"] is not None else "---"
    lines = [
        f"検出器: {st['mode']}",
        f"推定距離: {est}   (真値 {st['true_dist']:.2f} m)",
        f"反応半径: {st['radius']:.2f} m  /  解除: {st['release']:.2f} m",
    ]
    for i, s in enumerate(lines):
        cv.text((x0 + 16, y0 + 62 + 34 * i), s, size=22)
    y = y0 + 62 + 34 * len(lines) + 8
    for tr in sim.turrets:
        pan = math.degrees(sim.data.qpos[tr.pan_q])
        tilt = math.degrees(sim.data.qpos[tr.tilt_q])
        err = f"{tr.aim_err:.1f}°" if not math.isnan(tr.aim_err) else "-"
        if not tr.enabled:
            mode, col = "設置範囲外", GRAY
        elif tr.tracking:
            mode, col = "追従", RED
        else:
            mode, col = f"首振り {tr.scan_i + 1}/{len(tr.scan_angles)}", WHITE
        cv.text((x0 + 16, y), f"タレット [{mode}]  発話 x{sim.speech.count[tr.idx]}", size=20, color=col)
        cv.text((x0 + 16, y + 30), f"  pan {pan:+6.1f}°   tilt {tilt:+5.1f}°   照準誤差 {err}", size=19)
        y += 64
    cv.text((w - 20, 16), f"t = {st['t']:5.1f} s", size=22, anchor="ra")
    if abs(speed - 1.0) > 1e-6:          # 倍速の動画であることを常に表示する
        cv.box(w - 300, 10, w - 175, 48, (200, 30, 30), 0.85)
        cv.text((w - 237, 15), f"{speed:g}倍速", size=24, anchor="ma", stroke=0)
    if hint:
        cv.box(0, h - 44, w, h, (0, 0, 0), 0.5)
        cv.text((16, h - 34), hint, size=19, color=(235, 235, 235))
    else:
        draw_caption(cv, sim, w, h)


def scene_caption(sim) -> str:
    """いま何が起きているかを 1 行で説明する字幕 (動画用)."""
    st = sim.alarm.state.value
    glow = getattr(sim, "glow_state", "OFF")
    d = sim.alarm.last_dist
    active = any(t.enabled for t in sim.turrets)    # 動くタレットがあるか (設置範囲外のタレットは動かない)
    if st == "ALERT" and d is not None and sim.cfg.radius < d <= sim.alarm.release:
        return f"半径の外へ出ても、解除距離 {sim.alarm.release:.1f} m までは警報を続ける"
    if st == "ALERT":
        if not active:
            return "反応半径に侵入！ → 警報 ON (起動中のタレットが無いため、警告はしない)"
        if sim.t - sim.alarm.alert_started < 1.2:
            return "反応半径に侵入！ → タレットのてっぺんが赤くなり、侵入者へ振り向く"
        return "タレットが侵入者を追従し「You should run」と警告"
    ev = sim.alarm.events
    if ev and ev[-1][1].startswith("IDLE") and sim.t - ev[-1][0] < 3.0:
        return "範囲外へ → 警告を停止し、首振りに戻る" if active else "範囲外へ → 警報を解除"
    if glow == "APPROACH" and d is not None and d <= sim.cfg.radius + 0.6:
        return f"反応半径 {sim.cfg.radius:.1f} m のすぐ外を歩いても、警報は出さない"
    if glow == "APPROACH":
        return "アラームボットが人を検知 (まだ反応半径の外なので警報は出さない)"
    return "待機中: アラームボットが6カメラ+YOLOで監視中"


def draw_caption(cv: Canvas, sim, w: int, h: int):
    t = sim.t
    if t < 8.0:   # 冒頭のタイトル。画面の下の字幕のすぐ上に出す (3D ラベルより前面に出すため先に文字を確定)
        cv.finish()
        cv.box(w / 2 - 420, h - 180, w / 2 + 420, h - 70, (10, 10, 20), 0.78)
        cv.text((w / 2, h - 172), "アラームボット ＆ ニワトリタレット", size=40, color=YELLOW, anchor="mt")
        cv.text((w / 2, h - 112), "MuJoCo + YOLO11n による接近検知と警告ロボット", size=22, anchor="mt")
    s = scene_caption(sim)
    cv.box(20, h - 58, w - 20, h - 14, (0, 0, 0), 0.6)     # 画面の下の字幕
    cv.text((34, h - 48), s, size=21, color=(255, 240, 200))


# ---------------------------------------------------------------------- 右パネル
def draw_panel(panel_w: int, panel_h: int, sim, fonts: Fonts, event_log: list[str]) -> np.ndarray:
    img = np.full((panel_h, panel_w, 3), 24, np.uint8)
    cv = Canvas(img, fonts)
    cv.text((14, 10), "アラームボットの視界   6カメラ × YOLO11n", size=22, color=YELLOW)

    cell = (panel_w - 20) // 3
    rgbs, boxes, dets = sim.last_rgbs, sim.last_boxes, sim.last_dets
    near = min(dets, key=lambda d: d.dist) if dets else None
    top = 46
    for k in range(6):
        r, c = divmod(k, 3)
        x, y = 5 + c * (cell + 5), top + r * (cell + 5)
        if rgbs is not None:
            im = cv2.resize(rgbs[k], (cell, cell), interpolation=cv2.INTER_AREA)
            img[y:y + cell, x:x + cell] = im[:, :, ::-1]   # BGR → RGB
            s = cell / rgbs[k].shape[1]
            for (x1, y1, x2, y2, conf, cls) in boxes[k]:
                p1 = (int(x + x1 * s), int(y + y1 * s))
                p2 = (int(x + x2 * s), int(y + y2 * s))
                if cls != PERSON:          # 犬・猫: AI が人ではないと判定したもの (警報には使わない)
                    cv2.rectangle(img, p1, p2, ANIMAL, 2)
                    cv.text((p1[0], max(y + 20, p1[1] - 18)), f"{CLASS_NAMES[cls]} {conf:.2f} 人ではない",
                            size=13, color=ANIMAL)
                    continue
                d = next((d for d in dets if d.cam == k and abs(d.bbox[0] - x1) < 1e-3), None)
                # 採用した人の検出は赤、除外したもの (背が低い・タレット付近・背景・重複) はグレー
                cv2.rectangle(img, p1, p2, (255, 60, 60) if d else (150, 150, 150), 2)
                why = sim.last_rejected.get((k, round(x1, 2)), "重複")
                lab = f"人 {conf:.2f} | {d.dist:.2f}m" if d else f"人? {conf:.2f} {why}→除外"
                cv.text((p1[0], max(y + 20, p1[1] - 18)), lab, size=13,
                        color=(255, 230, 230) if d else (190, 190, 190))
            if near is not None and near.cam == k:
                cv2.rectangle(img, (x, y), (x + cell - 1, y + cell - 1), (255, 60, 60), 3)
        else:
            cv.text((x + cell // 2, y + cell // 2), "(GT mode)" if sim.use_gt else "waiting...",
                    size=18, color=GRAY, anchor="mm")
        cv.text((x + 5, y + 3), f"CAM{k} {k * 60}°", size=13, color=WHITE)

    # ---- 上から見たマップ
    my = top + 2 * (cell + 5) + 6
    mh = panel_h - my - 140
    draw_minimap(img, cv, 5, my, panel_w - 10, mh, sim)

    # ---- イベントログ
    ly = my + mh + 8
    cv.text((14, ly), "イベント", size=17, color=GRAY)
    for i, s in enumerate(event_log[-4:]):
        cv.text((14, ly + 24 + 24 * i), s, size=17)
    return cv.finish()


def draw_minimap(img, cv: Canvas, x0, y0, w, h, sim):
    img[y0:y0 + h, x0:x0 + w] = (36, 40, 44)
    bx, by = sim.cfg.bot_xy
    # 反応半径の周りと、タレットまでが入る広さにする
    span = max(sim.cfg.radius + sim.cfg.release_margin + 2.5, 6.0,
               *[math.hypot(t.cfg.x - bx, t.cfg.y - by) + 1.0 for t in sim.turrets])
    s = min(w, h) / (2 * span)
    cx, cy = x0 + w // 2, y0 + h // 2

    def px(p):
        return int(cx + (p[0] - bx) * s), int(cy - (p[1] - by) * s)

    alert = sim.alarm.state == AlarmState.ALERT
    cv2.circle(img, px((bx, by)), int(sim.cfg.radius * s), RED if alert else GREEN, 2, cv2.LINE_AA)
    cv2.circle(img, px((bx, by)), int(sim.alarm.release * s), (120, 120, 120), 1, cv2.LINE_AA)
    if math.isfinite(sim.cfg.max_turret_distance):      # タレットを設置できる範囲 (上限ありのときだけ)
        cv2.circle(img, px((bx, by)), int(sim.cfg.max_turret_distance * s), (60, 110, 220), 1, cv2.LINE_AA)
    cv2.circle(img, px((bx, by)), 6, YELLOW, -1, cv2.LINE_AA)
    for tr in sim.turrets:
        p = px((tr.cfg.x, tr.cfg.y))
        yaw = tr.geom.base_yaw + float(sim.data.qpos[tr.pan_q])
        q = (int(p[0] + 18 * math.cos(yaw)), int(p[1] - 18 * math.sin(yaw)))
        col = (245, 245, 235) if tr.enabled else (120, 120, 120)
        cv2.circle(img, p, 6, col, -1, cv2.LINE_AA)
        cv2.line(img, p, q, RED if tr.tracking else col, 2, cv2.LINE_AA)
    for a in sim.animals.positions():            # 犬・猫
        cv2.circle(img, px(a), 4, ANIMAL, -1, cv2.LINE_AA)
    tp = sim.true_xy()
    cv2.circle(img, px(tp), 5, CYAN, -1, cv2.LINE_AA)
    for d in sim.last_dets:
        cv2.drawMarker(img, px(d.world_xy), (255, 80, 80), cv2.MARKER_CROSS, 14, 2)
    est = sim.tracker.predict(sim.t)
    if est is not None and alert:
        cv2.circle(img, px(est), 9, (255, 80, 80), 1, cv2.LINE_AA)
    cv.text((x0 + 8, y0 + 6), "上から見た図", size=15, color=GRAY)
    cv.text((x0 + w - 8, y0 + 6), "● 侵入者  + 推定位置", size=14, color=CYAN, anchor="ra")
    cv.text((x0 + w - 8, y0 + 26), "● 犬・猫", size=14, color=ANIMAL, anchor="ra")
    legend = "円: 緑/赤=反応半径  灰=解除" + ("  青=タレット設置範囲" if math.isfinite(sim.cfg.max_turret_distance) else "")
    cv.text((x0 + w - 8, y0 + h - 22), legend, size=13,
            color=GRAY, anchor="ra")
