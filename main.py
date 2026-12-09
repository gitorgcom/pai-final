# SPDX-License-Identifier: AGPL-3.0-or-later
"""アラームボット ＆ ニワトリタレット シミュレーション 起動スクリプト.

使い方:
  uv run python main.py live                  # 操作できるリアルタイム実行 (地面クリックで侵入者が移動)
  uv run python main.py live --save           # 操作した様子を videos/live_YYYYmmdd_HHMMSS.mp4 に保存
  uv run python main.py record                # シナリオどおりの提出用動画を videos/alarmbot_demo.mp4 に書き出す
  uv run python main.py snapshot --time 14    # 14 秒時点の画面を画像で保存
  オプション: --config 別の設定ファイル / --radius 反応半径を上書き / --gt AI を使わず真値で判定
             --auto (live) シナリオ再生で始める / --seconds (live) 指定秒数で終了
             --out 出力ファイル / --duration (record) シミュレーションする長さ [s]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _ensure_dedicated_gpu():
    """NVIDIA Optimus 搭載のノート PC で、OpenGL 描画を内蔵 GPU ではなく NVIDIA GPU で行わせる.

    この環境変数はプロセス起動時にしか効かないため、未設定なら自分自身を起動し直す。
    (NVIDIA GPU が無い PC では何も起きない)
    """
    if os.name == "nt" and "SHIM_MCCOMPAT" not in os.environ:
        env = dict(os.environ, SHIM_MCCOMPAT="0x800000001", PYTHONIOENCODING="utf-8")
        sys.exit(subprocess.call([sys.executable, *sys.argv], env=env))


def main():
    ap = argparse.ArgumentParser(description="アラームボット ＆ ニワトリタレット (MuJoCo + YOLO)")
    ap.add_argument("mode", choices=["live", "record", "snapshot"])
    ap.add_argument("--config", default=str(ROOT / "config.toml"))
    ap.add_argument("--radius", type=float, help="反応半径 [m] を上書き")
    ap.add_argument("--gt", action="store_true", help="YOLO を使わず真の位置で判定 (デバッグ用)")
    ap.add_argument("--out", help="出力ファイル")
    ap.add_argument("--duration", type=float, help="record の長さ [s]")
    ap.add_argument("--time", type=float, default=14.0, help="snapshot の時刻 [s]")
    ap.add_argument("--auto", action="store_true", help="live をシナリオ再生で始める")
    ap.add_argument("--save", action="store_true", help="live の様子を動画に保存する")
    ap.add_argument("--seconds", type=float, help="live を指定秒数で自動終了")
    args = ap.parse_args()

    _ensure_dedicated_gpu()
    from alarmbot.app import run_live, run_record, run_snapshot
    from alarmbot.config import load_config

    cfg = load_config(args.config)
    if args.radius:
        cfg.radius = args.radius
    if args.gt:
        cfg.det["use_ground_truth"] = True

    if args.mode == "live":
        save = None
        if args.save:
            save = Path(args.out or ROOT / "videos" / f"live_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
        run_live(cfg, ROOT, args.seconds, args.auto, save)
    elif args.mode == "record":
        run_record(cfg, ROOT, Path(args.out or ROOT / "videos" / "alarmbot_demo.mp4"), args.duration)
    else:
        run_snapshot(cfg, ROOT, Path(args.out or ROOT / "videos" / f"snapshot_{args.time:.0f}s.png"), args.time)


if __name__ == "__main__":
    main()
