# SPDX-License-Identifier: AGPL-3.0-or-later
"""アラームボットの「目」: 6 台のカメラ画像から YOLO で人物を検出し、深度画像で 3 次元位置を推定する.

処理の流れ
  1. 6 台の検出カメラで RGB 画像と深度画像をレンダリング
  2. YOLO (COCO 学習済み, class 0 = person) で人物の bounding box を推定  ← AI (推論)
  3. bbox の胴体部分の深度を取り出し、ピンホールカメラモデルで逆投影して
     カメラ座標 → ワールド座標へ座標変換 → アラームボットからの距離と方位を算出
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

from .scene import CAMERA_FOVY, NUM_CAMERAS

# YOLO (COCO で学習済み) のクラス番号: 0 = 人、15 = 猫、16 = 犬
PERSON, CAT, DOG = 0, 15, 16
CLASS_NAMES = {PERSON: "人", CAT: "猫", DOG: "犬"}

BODY_HALF_DEPTH = 0.10   # 体の表面 → 体の中心 までの補正量 [m]
MIN_PERSON_HEIGHT = 1.0      # これより背の低い物は人ではないとみなす [m] (モデルの背: 人 約 1.8 m、犬 約 0.65 m、猫 耳の先まで約 0.4 m)
MIN_PERSON_HEIGHT_CUT = 1.2  # 枠が画像の左右の端で切れているときの基準 [m]。背の推定がずれやすいので厳しくする
                             # (人なら、視野が重なる隣のカメラに全身が写るので見逃しにくい)
MAX_VALID_DEPTH = 25.0   # これより遠い深度は背景 (空) とみなす
MAX_DETECT_RANGE = 8.0   # アラームボットからこれより遠い検出は警報の判定に使わない [m] (反応半径は 3 m。遠くの背景の誤検出を除く)


@dataclass
class PersonDetection:
    cam: int
    conf: float
    bbox: tuple[float, float, float, float]   # x1, y1, x2, y2 [px]
    world_xy: np.ndarray                       # 推定位置 (x, y) [m]
    dist: float                                # アラームボットからの水平距離 [m]


class CameraRig:
    """アラームボットに固定された検出カメラ群 (内部・外部パラメータを保持)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, size: int, bot_xy):
        self.size = size
        self.ids = [model.camera(f"det_cam_{k}").id for k in range(NUM_CAMERAS)]
        # 内部パラメータ: 焦点距離 f [px] = (H/2) / tan(fovy/2)
        self.f = (size / 2) / math.tan(math.radians(CAMERA_FOVY) / 2)
        self.c = size / 2
        # 外部パラメータ: アラームボットは固定なので初期姿勢をそのまま使う
        mujoco.mj_forward(model, data)
        self.pos = [data.cam_xpos[i].copy() for i in self.ids]
        self.rot = [data.cam_xmat[i].reshape(3, 3).copy() for i in self.ids]
        self.bot_xy = np.asarray(bot_xy, dtype=float)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[2] = 0   # 可視化専用の円やレーザーはカメラに写さない

    def render(self, renderer: mujoco.Renderer, data: mujoco.MjData):
        """全カメラの (BGR 画像, 深度画像[m]) を返す."""
        rgbs, depths = [], []
        for cid in self.ids:
            renderer.update_scene(data, camera=cid, scene_option=self.opt)
            rgbs.append(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
        renderer.enable_depth_rendering()
        for cid in self.ids:
            renderer.update_scene(data, camera=cid, scene_option=self.opt)
            depths.append(renderer.render().copy())
        renderer.disable_depth_rendering()
        return rgbs, depths

    def backproject(self, cam: int, u: float, v: float, depth: float) -> np.ndarray:
        """画素 (u, v) と深度から、その点のワールド座標を求める (ピンホールモデルの逆投影)."""
        xc = (u - self.c) * depth / self.f
        yc = -(v - self.c) * depth / self.f
        p_cam = np.array([xc, yc, -depth])      # MuJoCo のカメラは -z 方向を向く
        return self.pos[cam] + self.rot[cam] @ p_cam

    def object_height(self, cam: int, u: float, v_top: float, v_bottom: float, p: np.ndarray) -> float:
        """枠の上端と下端を通る視線が、物のある距離でどの高さを通るかを求め、物の背の高さ [m] を返す."""
        c = self.pos[cam]
        dist_h = float(np.linalg.norm(p[:2] - c[:2]))           # カメラから物までの水平距離
        z = []
        for v in (v_top, v_bottom):
            ray = self.rot[cam] @ np.array([(u - self.c) / self.f, -(v - self.c) / self.f, -1.0])
            s = dist_h / max(float(np.linalg.norm(ray[:2])), 1e-9)
            z.append(c[2] + s * ray[2])
        return z[0] - z[1]


class PersonDetector:
    def __init__(self, model_path: str, conf: float, imgsz: int):
        from ultralytics import YOLO   # 起動を速くするため遅延 import
        from ultralytics.utils.events import events
        events.enabled = False         # Ultralytics の匿名の利用状況の送信を、この実行の間だけ止める (設定ファイルは変えない)
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, rgbs: list[np.ndarray]):
        """各画像の検出枠を返す: list[list[(x1,y1,x2,y2,conf,cls)]].

        人に加えて犬と猫も認識させ、画面で「人ではない」と分かるようにする。警報に使うのは人だけ (localize)。
        """
        results = self.model.predict(rgbs, imgsz=self.imgsz, conf=self.conf,
                                     classes=[PERSON, CAT, DOG], verbose=False)
        out = []
        for r in results:
            boxes = []
            if r.boxes is not None and len(r.boxes):
                for xyxy, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                      r.boxes.cls.cpu().numpy()):
                    boxes.append((*map(float, xyxy), float(c), int(k)))
            out.append(boxes)
        return out


def localize(rig: CameraRig, boxes_per_cam, depths, ignore_xy=(), ignore_r: float = 0.6,
             rejected: dict | None = None) -> list[PersonDetection]:
    """bbox + 深度画像 → ワールド座標上の人物位置.

    ignore_xy: 自分の設置物 (タレット) の位置。YOLO はロボットのタレットを人と誤検出することが
    あるため、既知の設置位置から ignore_r 以内の検出は捨てる (静的物体マスク)。
    rejected: 渡すと、人の枠を除外した理由を {(カメラ番号, 枠の左端 x1): 理由} の形で書き込む (画面表示用)。
    """
    def reject(cam, x1, why):
        if rejected is not None:
            rejected[(cam, round(x1, 2))] = why

    dets: list[PersonDetection] = []
    for cam, boxes in enumerate(boxes_per_cam):
        depth = depths[cam]
        h, w = depth.shape
        for x1, y1, x2, y2, conf, cls in boxes:
            if cls != PERSON:                    # 犬・猫は警報の対象にしない
                continue
            bw, bh = x2 - x1, y2 - y1
            # 胴体付近 (横は中央 30%、縦は上から 20%〜55%) の深度だけを使う
            u0, u1 = int(max(0, x1 + 0.35 * bw)), int(min(w, x2 - 0.35 * bw + 1))
            v0, v1 = int(max(0, y1 + 0.20 * bh)), int(min(h, y1 + 0.55 * bh + 1))
            patch = depth[v0:v1, u0:u1].ravel()
            patch = patch[(patch > 0.05) & (patch < MAX_VALID_DEPTH)]
            if patch.size < 4:
                reject(cam, x1, "深度なし")
                continue
            z = float(np.percentile(patch, 30))     # 手前側 (=人物表面) を頑健に取る
            # 背景を拾っていないか確認: 人の背丈 (約 1.75 m) と枠の高さから距離の目安を出し、深度がその 1.5 倍以上遠ければ捨てる
            if z > 1.5 * rig.f * 1.75 / max(bh, 1.0):
                reject(cam, x1, "背景")
                continue
            u = 0.5 * (x1 + x2)
            v = 0.5 * (v0 + v1)
            p = rig.backproject(cam, u, v, z)
            # 大きさの確認: YOLO は犬を人と判定することがあるので、背の高さを測って低すぎる物は除外する。
            # 枠の上下が画像の端で切れているとき (すぐ近くにいる人など) は背を測れないので、この確認はしない
            cut = x1 < EDGE_PX or x2 > w - EDGE_PX              # 画像の左右の端で切れている
            min_h = MIN_PERSON_HEIGHT_CUT if cut else MIN_PERSON_HEIGHT
            if y1 > EDGE_PX and y2 < h - EDGE_PX and rig.object_height(cam, u, y1, y2, p) < min_h:
                reject(cam, x1, "背が低い")
                continue
            # 表面 → 体の中心へ、視線方向に少し奥へ補正
            ray = p - rig.pos[cam]
            ray_xy = ray[:2] / (np.linalg.norm(ray[:2]) + 1e-9)
            xy = p[:2] + BODY_HALF_DEPTH * ray_xy
            if any(np.hypot(xy[0] - ix, xy[1] - iy) < ignore_r for ix, iy in ignore_xy):
                reject(cam, x1, "タレット付近")
                continue
            dist = float(np.linalg.norm(xy - rig.bot_xy))
            if dist > MAX_DETECT_RANGE:
                reject(cam, x1, "遠すぎる")
                continue
            det = PersonDetection(cam, conf, (x1, y1, x2, y2), xy, dist)
            det.cut = cut
            dets.append(det)
    return merge_duplicates(dets)


EDGE_PX = 4


def merge_duplicates(dets: list[PersonDetection], radius: float = 0.8) -> list[PersonDetection]:
    """カメラの重なり部分で同じ人物が 2 回検出されたら 1 つにまとめる.

    画像の端で体が切れている検出は位置がずれやすいので、全身が写っている方を優先し、
    同条件なら信頼度の高い方を残す。
    """
    dets = sorted(dets, key=lambda d: (getattr(d, "cut", False), -d.conf))
    kept: list[PersonDetection] = []
    for d in dets:
        if all(np.linalg.norm(d.world_xy - k.world_xy) > radius for k in kept):
            kept.append(d)
    return kept
