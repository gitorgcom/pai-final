# SPDX-License-Identifier: AGPL-3.0-or-later
"""実行モード.

live     : 1 つのウィンドウで操作する。地面をクリックすると侵入者がそこへ移動する。音声はスピーカーから出る。
           --save を付けると、操作した様子を音声付き MP4 に保存する。
record   : シナリオどおりに動かした提出用の動画 (MP4, 音声付き) をオフラインで書き出す
snapshot : 指定時刻の画面を 1 枚保存する
"""
from __future__ import annotations

import math
import queue
import subprocess
import threading
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .config import Config
from .overlay import (INSET_H, INSET_W, INSET_X, INSET_Y, STATE_W, Canvas, Fonts, draw_main_overlay, draw_panel,
                      floor_point, free_camera, project)
from .sim import AlarmSim
from .speech import AudioTrack, LivePlayer

PANEL_W = 560
WIN = "AlarmBot and Chicken Turret"   # OpenCV のウィンドウ名は日本語が文字化けするため英語
WALK_SPEED = 1.0
RUN_SPEED = 2.6

# 視点の初期値 (注視点, 距離, 方位角, 仰角)
VIEW0 = dict(lookat=(-0.3, 0.8, 0.7), distance=10.5, azimuth=105.0, elevation=-22.0)
CAPTION_H = 60                       # 画面の下の字幕 (live では操作説明) の帯の高さ [px]


def _print_warnings(cfg: Config):
    for w in cfg.warnings:
        print("[警告]", w)


def _wheel_delta(flags: int) -> int:
    """マウスのコールバックの flags から、ホイールの回転量を取り出す (前へ回すと正、1 ノッチ = 120).

    回転量は flags の上位 16 ビットに符号付きで入っている。OpenCV 5 の Python 版には
    cv2.getMouseWheelDelta が無いため、自分で取り出す。
    """
    d = (flags >> 16) & 0xFFFF
    return d - 0x10000 if d >= 0x8000 else d


def _event_log(sim: AlarmSim) -> list[str]:
    return [f"{t:5.1f}s  {s}" for t, s in sim.alarm.events]


class _RecordCam:
    """record / snapshot 用の視点.

    アラームボット・タレット・侵入者が全員画面に入り、左上の状態パネルやアップ映像、下の字幕に
    隠れないように、注視点 (3 者の重心) と距離を毎コマ決め、なめらかに追従させる。
    """

    MARGIN = 40          # 画面の端・パネルから空ける余白 [px]
    TOP = 60             # 右上の時刻表示の下から使う [px]
    OMEGA = 8.0          # 視点の追従の速さ [rad/s] (大きいほど速く追う)

    def __init__(self, sim: AlarmSim, w: int, h: int):
        self.w, self.h = w, h
        self.fovy = float(sim.model.vis.global_.fovy)
        bx, by = sim.cfg.bot_xy
        self.fixed = [np.array([bx, by, 0.0])]
        self.fixed += [np.array([tr.cfg.x, tr.cfg.y, tr.platform_h + 0.9]) for tr in sim.turrets]
        m = self.MARGIN
        self.inset = (INSET_X - m, 0, INSET_X + INSET_W + m, INSET_Y + INSET_H + m)   # 左上のアップ映像
        self.panel = (0, 0, 20 + STATE_W + m, 20 + 176 + 64 * len(sim.turrets) + m)  # 左上の状態パネル
        self.state: np.ndarray | None = None    # (注視点 x, y, 距離)
        self.vel = np.zeros(3)

    def _ok(self, cam, pts) -> bool:
        m = self.MARGIN
        for p in pts:
            uv = project(cam, self.fovy, self.w, self.h, p)
            if uv is None or not (m <= uv[0] <= self.w - m and self.TOP <= uv[1] <= self.h - CAPTION_H - m):
                return False
            for x0, y0, x1, y1 in (self.inset, self.panel):
                if x0 <= uv[0] <= x1 and y0 <= uv[1] <= y1:
                    return False
        return True

    def _goal(self, t: float, intruder_xy) -> np.ndarray:
        ix, iy = float(intruder_xy[0]), float(intruder_xy[1])
        pts = self.fixed + [np.array([ix, iy, 1.9]), np.array([ix, iy, 0.0])]
        center = np.mean([p[:2] for p in pts[:-1]], axis=0)       # 3 者の重心を注視点にする
        az = self._azimuth(t)
        best = None
        # 注視点を侵入者の側へ少しずらす候補も試し、全員が収まる一番近い距離を選ぶ
        for shift in (0.0, 0.15, 0.3, 0.45, 0.6):
            c = center + shift * (np.array([ix, iy]) - center)
            for dist in np.arange(VIEW0["distance"], 24.0, 0.25):
                if self._ok(free_camera((c[0], c[1], VIEW0["lookat"][2]), dist, az, VIEW0["elevation"]), pts):
                    if best is None or dist + 3 * shift < best[0]:
                        best = (dist + 3 * shift, np.array([c[0], c[1], dist]))
                    break
        return best[1] if best else np.array([center[0], center[1], 18.0])

    @staticmethod
    def _azimuth(t: float) -> float:
        return VIEW0["azimuth"] + 7 * math.sin(2 * math.pi * t / 40)   # ゆっくり左右に振る

    def __call__(self, t: float, intruder_xy, dt: float | None = None):
        goal = self._goal(t, intruder_xy)
        if self.state is None or dt is None:
            self.state, self.vel = goal, np.zeros(3)
        else:
            # 臨界減衰のばね (2 次遅れ) で追従: 目標が急に変わっても視点は急発進しない
            w = self.OMEGA
            self.vel += (w * w * (goal - self.state) - 2 * w * self.vel) * dt
            self.state = self.state + self.vel * dt
        x, y, dist = self.state
        return free_camera((x, y, VIEW0["lookat"][2]), dist, self._azimuth(t), VIEW0["elevation"])


def _closeups(sim: AlarmSim):
    """左上に出すタレットのアップ映像用カメラ (アラームボットは目立たない設定なのでアップにしない)."""
    cams = []
    if sim.turrets:
        tr = sim.turrets[0]
        # 首の向きに半分だけ追従して、顔が斜め前から見えるようにする
        yaw = math.degrees(tr.geom.base_yaw + 0.5 * float(sim.data.qpos[tr.pan_q]))
        cams.append(("ニワトリタレット", free_camera((tr.cfg.x, tr.cfg.y, tr.platform_h + 0.45), 1.7,
                                                    yaw + 180 - 35, -8)))
    return cams


def _compose(sim: AlarmSim, renderer: mujoco.Renderer, cam, fonts: Fonts, panel_h: int,
             hint: str | None = None, inset_r: mujoco.Renderer | None = None,
             speed: float = 1.0) -> np.ndarray:
    renderer.update_scene(sim.data, camera=cam)
    img = renderer.render().copy()
    labels = []
    bubble = None
    if inset_r is not None:            # タレットのアップ映像を、左上の状態パネルの右に並べる
        for k, (name, c) in enumerate(_closeups(sim)):
            inset_r.update_scene(sim.data, camera=c)
            x0, y0 = INSET_X + k * (INSET_W + 10), INSET_Y
            img[y0:y0 + INSET_H, x0:x0 + INSET_W] = inset_r.render()
            cv2.rectangle(img, (x0, y0), (x0 + INSET_W - 1, y0 + INSET_H - 1), (240, 240, 240), 2)
            labels.append(((x0 + 8, y0 + 6), name))
            if k == 0 and sim.turrets and sim.speech.speaking == 0:
                bubble = (x0 + INSET_W // 2, y0 + 14)
    cv = Canvas(img, fonts)
    for xy, name in labels:
        cv.text(xy, name, size=17)
    if bubble:                         # タレットのアップに吹き出しを出す
        bx_, by_ = bubble
        cv.box(bx_ - 95, by_ + 24, bx_ + 95, by_ + 58, (255, 255, 255), 1.0)
        cv.text((bx_, by_ + 51), "You should run!", size=21, color=(200, 20, 20), anchor="ms", stroke=0)
    draw_main_overlay(cv, sim, cam, float(sim.model.vis.global_.fovy), hint, speed)
    panel = draw_panel(PANEL_W, panel_h, sim, fonts, _event_log(sim))
    return np.concatenate([cv.finish(), panel], axis=1)


def _mux(video: Path, audio: Path, out: Path, speed: float = 1.0):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    # 倍速の動画では、音声も声の高さを変えずに速くする (FFmpeg の atempo フィルタ)
    afilter = ["-filter:a", f"atempo={speed:g}"] if abs(speed - 1.0) > 1e-6 else []
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio), *afilter,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(out)], check=True)
    video.unlink(missing_ok=True)
    audio.unlink(missing_ok=True)


class _VideoOut:
    """フレーム (RGB) を MP4 に書き、最後に音声トラックと合成する."""

    def __init__(self, out: Path, w: int, h: int, fps: int):
        import imageio_ffmpeg
        self.out = Path(out)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_v = self.out.with_name(self.out.stem + "_noaudio.mp4")
        self.tmp_a = self.out.with_name(self.out.stem + "_audio.wav")
        self.w = imageio_ffmpeg.write_frames(str(self.tmp_v), (w, h), fps=fps, codec="libx264",
                                             pix_fmt_out="yuv420p", quality=8, macro_block_size=8)
        self.w.send(None)
        self.n = 0

    def write(self, frame: np.ndarray):
        self.w.send(np.ascontiguousarray(frame).tobytes())
        self.n += 1

    def close(self, audio: AudioTrack, fps: int, speed: float = 1.0):
        self.w.close()
        audio.trim(self.n / fps * speed)          # 音声トラックはシミュレーション時間で作ってある
        audio.save(self.tmp_a)
        _mux(self.tmp_v, self.tmp_a, self.out, speed)
        note = f"、{speed:g} 倍速" if abs(speed - 1.0) > 1e-6 else ""
        print(f"保存しました: {self.out}  ({self.n / fps:.1f} 秒{note})")


# ====================================================================== live
def run_live(cfg: Config, root: Path, seconds: float | None = None, auto: bool = False,
             save: Path | None = None):
    _print_warnings(cfg)
    sim = AlarmSim(cfg, root)
    if not auto:
        sim.intruder.auto = False          # クリックされるまでその場に立っている
    m = sim.model
    W, H = int(cfg.record.get("width", 1920)), int(cfg.record.get("height", 1080))
    fps = int(cfg.record.get("fps", 30))
    main_w = W - PANEL_W
    main_r = mujoco.Renderer(m, H, main_w)
    det_r = mujoco.Renderer(m, sim.rig.size, sim.rig.size)
    inset_r = mujoco.Renderer(m, INSET_H, INSET_W)
    fovy = float(m.vis.global_.fovy)
    player = LivePlayer(sim.voices)
    fonts = Fonts()
    view = free_camera(**VIEW0)
    rec = _VideoOut(save, W, H, fps) if save else None
    audio = AudioTrack(sim.voices, 60.0) if save else None

    # ---- マウス操作
    ms = {"down": None, "drag": False, "last": None}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            ms["down"], ms["drag"], ms["last"] = (x, y), False, (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON) and ms["down"]:
            dx, dy = x - ms["last"][0], y - ms["last"][1]
            if abs(x - ms["down"][0]) + abs(y - ms["down"][1]) > 6:
                ms["drag"] = True
            if ms["drag"]:                  # ドラッグ: 視点を回転
                view.azimuth -= 0.3 * dx
                view.elevation = float(np.clip(view.elevation - 0.3 * dy, -89, -5))
            ms["last"] = (x, y)
        elif ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            clicked = ev == cv2.EVENT_RBUTTONUP or not ms["drag"]
            ms["down"], ms["drag"] = None, False
            if clicked and x < main_w:
                p = floor_point(view, fovy, main_w, H, x, y)
                if p is not None:
                    p = np.clip(p, -14, 14)
                    speed = RUN_SPEED if ev == cv2.EVENT_RBUTTONUP else WALK_SPEED
                    sim.intruder.set_goal(float(p[0]), float(p[1]), speed)
        elif ev == cv2.EVENT_MOUSEWHEEL:   # ホイール: 前へ回すと近づき、手前へ回すと離れる
            delta = _wheel_delta(flags)
            if delta:
                view.distance = float(np.clip(view.distance * (0.9 if delta > 0 else 1 / 0.9), 2.0, 30.0))

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1600, 900)
    cv2.setMouseCallback(WIN, on_mouse)

    # ---- YOLO 推論は別スレッドで行い、シミュレーションと画面を止めない
    req: queue.Queue = queue.Queue(maxsize=1)
    res: queue.Queue = queue.Queue()

    def worker():
        while True:
            item = req.get()
            if item is None:
                return
            t_cap, rgbs, depths = item
            res.put((t_cap, rgbs, depths, sim.run_detector(rgbs)))

    busy = False
    if not sim.use_gt:
        threading.Thread(target=worker, daemon=True).start()

    print("live モード: 地面を左クリック=歩く / 右クリック=走る / ドラッグ=視点回転 / ホイール=ズーム")
    print("             A=自動シナリオ  R=侵入者を初期位置へ  C=視点リセット  Space=一時停止  Q/Esc=終了")
    paused = False
    wall_prev = time.perf_counter()
    next_frame_t = 0.0
    frame = None
    while True:
        now = time.perf_counter()
        # 1 コマの描画には 0.1〜0.2 秒ほどかかるので、その分だけシミュレーションを進めて実時間に合わせる。
        # ウィンドウを動かしている間などに長く止まった場合は、0.5 秒分までしか進めない
        dt_wall, wall_prev = min(now - wall_prev, 0.5), now
        if not paused:
            target = sim.t + dt_wall
            while sim.t < target:
                sim.step()
                for ev in sim.speech.drain():
                    player.handle(ev)
                    if audio:
                        audio.handle(ev)
        # ---- 検出
        if sim.use_gt:
            if sim.detection_due():
                sim.ground_truth_measure()
        elif not busy and sim.detection_due():
            req.put(sim.capture(det_r))
            busy = True
        while not res.empty():
            sim.apply_detection(*res.get())
            busy = False
        sim.update_visuals()

        mode = "自動シナリオ" if sim.intruder.auto else "クリック操作"
        hint = (f"[{mode}]  左クリック: 歩く   右クリック: 走る   ドラッグ: 視点   ホイール: ズーム   "
                f"A: 自動   R: リセット   Space: 停止   Q: 終了" + ("   ● REC" if rec else ""))
        frame = _compose(sim, main_r, view, fonts, H, hint, inset_r)
        cv2.imshow(WIN, frame[:, :, ::-1])
        if rec and not paused:
            while next_frame_t <= sim.t:     # シミュレーション時刻に合わせて一定 fps で書く
                rec.write(frame)
                next_frame_t += 1.0 / fps

        key = cv2.waitKey(1) & 0xFF
        if ord("A") <= key <= ord("Z"):     # Caps Lock がオンでも同じように反応させる
            key += ord("a") - ord("A")
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("a"):
            sim.intruder.start_auto()
        elif key == ord("r"):
            sim.intruder.pos = np.array(cfg.intruder_start, float)
            sim.intruder.auto, sim.intruder.manual_goal = False, None
        elif key == ord("c"):
            view = free_camera(**VIEW0)
        elif key == ord(" "):
            paused = not paused
        if seconds is not None and sim.t >= seconds:
            break

    player.stop()
    req.put(None)
    cv2.destroyAllWindows()
    if rec:
        rec.close(audio, fps)
    print("イベント:")
    for s in _event_log(sim):
        print("  ", s)
    print("評価:")
    for s in sim.summary():
        print("  ", s)


# ====================================================================== record
def run_record(cfg: Config, root: Path, out: Path, duration: float | None = None):
    _print_warnings(cfg)
    rec = cfg.record
    fps = int(rec.get("fps", 30))
    W, H = int(rec.get("width", 1920)), int(rec.get("height", 1080))
    duration = float(duration or rec.get("duration", 40.0))
    speed = float(rec.get("speed", 1.0))      # 2.0 なら 2 倍速の動画になる

    sim = AlarmSim(cfg, root)
    main_r = mujoco.Renderer(sim.model, H, W - PANEL_W)
    det_r = mujoco.Renderer(sim.model, sim.rig.size, sim.rig.size)
    inset_r = mujoco.Renderer(sim.model, INSET_H, INSET_W)
    fonts = Fonts()
    audio = AudioTrack(sim.voices, duration)
    video = _VideoOut(out, W, H, fps)
    view = _RecordCam(sim, W - PANEL_W, H)

    n_frames = int(duration / speed * fps)
    t0 = time.perf_counter()
    for f in range(n_frames):
        t_frame = f * speed / fps                 # 1 コマごとに speed / fps 秒ずつ進める
        while sim.t < t_frame:
            if sim.detection_due():
                sim.detect_sync(det_r)
            sim.step()
            for ev in sim.speech.drain():
                audio.handle(ev)
        sim.update_visuals()
        cam = view(sim.t, sim.intruder.pos, speed / fps)
        video.write(_compose(sim, main_r, cam, fonts, H, None, inset_r, speed))
        if f % (fps * 4) == 0:
            print(f"  {t_frame:5.1f}/{duration:.0f} s  状態={sim.alarm.state.value:<5}  "
                  f"経過 {time.perf_counter() - t0:5.1f} s", flush=True)
    video.close(audio, fps, speed)
    print("イベント:")
    for s in _event_log(sim):
        print("  ", s)
    print("評価:")
    for s in sim.summary():
        print("  ", s)
    return sim


# ====================================================================== snapshot
def run_snapshot(cfg: Config, root: Path, out: Path, t_end: float):
    """指定時刻まで進めた 1 枚の画像を保存 (動作確認・レポート用)."""
    sim = AlarmSim(cfg, root)
    W, H = int(cfg.record.get("width", 1920)), int(cfg.record.get("height", 1080))
    main_r = mujoco.Renderer(sim.model, H, W - PANEL_W)
    det_r = mujoco.Renderer(sim.model, sim.rig.size, sim.rig.size)
    inset_r = mujoco.Renderer(sim.model, INSET_H, INSET_W)
    fonts = Fonts()
    while sim.t < t_end:
        if sim.detection_due():
            sim.detect_sync(det_r)
        sim.step()
        sim.speech.drain()
    sim.update_visuals()
    cam = _RecordCam(sim, W - PANEL_W, H)(sim.t, sim.intruder.pos)
    frame = _compose(sim, main_r, cam, fonts, H, None, inset_r)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(out.suffix or ".png", frame[:, :, ::-1])
    if not ok:
        raise RuntimeError(f"画像の変換に失敗しました: {out}")
    out.write_bytes(buf.tobytes())   # 日本語を含むパスにも保存できるよう imencode を使う
    print(f"保存しました: {out}  (t={sim.t:.1f}s, 状態={sim.alarm.state.value})")
