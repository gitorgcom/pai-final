# アラームボット ＆ ニワトリタレット（MuJoCo + YOLO）

地面に置いた小さな半透明の **アラームボット** が、6 台のカメラと AI（YOLO11n）で人を見つけ、
反応半径（初期値 3 m）に入ると、離れた高台にある **ニワトリタレット** が侵入者の方を向き、
トサカを赤く点滅させて「You should run」と警告するシミュレーションです。
反応半径の中や周りでは犬と猫も歩き回り、AI が人だけに反応できているかを確かめられます。

| 装置 | 役割 |
|---|---|
| アラームボット | 目立たない小型デバイス。人の認識（YOLO）と接近の判定をすべて行う |
| ニワトリタレット | 目立つ警告役。待機中は 180° の範囲で首を振り、反応時は侵入者へ首を向けて警告する（逆運動学） |
| 犬・猫 | 人ではない動物。YOLO が人と見誤ることがあるため、背の高さの確認と組み合わせて警報の対象から外す |

## 動作環境

- Windows 10 で動作を確認（Windows 11 は未確認）
- [uv](https://docs.astral.sh/uv/)（Python 3.12 は uv が用意します）

## セットアップ

```powershell
uv sync
```

YOLO の学習済みモデル（約 5.6 MB）は、初回実行時に自動でダウンロードされます。

## 実行

```powershell
uv run python main.py live
```

| 操作 | 動き |
|---|---|
| 地面を左クリック ／ 右クリック | 侵入者がそこへ歩く ／ 走る |
| 左ドラッグ ／ ホイール | 視点の回転 ／ ズーム |
| A | 自動シナリオを再生 |
| R ／ C | 侵入者を初期位置へ ／ 視点を元に戻す |
| Space ／ Q | 一時停止 ／ 終了 |

```powershell
uv run python main.py record
```

シナリオどおりに動かした様子を、音声付きの動画（MP4）として `videos/alarmbot_demo.mp4` に書き出します。
初期設定では、等速で約 1 分 30 秒の動画になります。書き出しには 10 分ほどかかります（PC の性能によります）。

反応半径・タレットの位置と高台の高さ・侵入者のシナリオ・犬と猫の歩く道などは、`config.toml` で変更できます。

## ライセンス

このリポジトリは **GNU Affero General Public License v3.0 以降（AGPL-3.0-or-later）** で公開しています（[LICENSE](LICENSE)）。
人物検出に使っている Ultralytics YOLO が AGPL-3.0 のため、それに合わせています。
ただし、`alarmvoice/` の音声ファイルは TTSMaker で作成したもので、AGPL-3.0 の対象外です。利用条件は TTSMaker の規約に従います。

## 出典

- **着想**：Riot Games 社のゲーム [VALORANT](https://playvalorant.com/) のアビリティ「Alarmbot」「Turret」
  （参考：[Liquipedia](https://liquipedia.net/valorant/Killjoy)）。名前と首振りの範囲（パッチ 8.0 より前の 180°）のみを参考にしています。
  ゲームの画像・3D モデル・音声・プログラムは使っていません。形はすべて MuJoCo の基本図形で作ったオリジナルです。
  VALORANT は Riot Games, Inc. の商標です。このリポジトリは学習用に作成したもので、Riot Games とは関係がなく、同社の承認を受けたものではありません。
- **警告音声**：`alarmvoice/` の音声は、[TTSMaker](https://ttsmaker.com/) で作成しました（商用利用可）。
- **使用ソフトウェア**：[MuJoCo](https://github.com/google-deepmind/mujoco)（Apache-2.0）、
  [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)（AGPL-3.0）、PyTorch、OpenCV、NumPy、Pillow、
  imageio-ffmpeg。いずれもリポジトリには含めず、`uv sync` で導入します。
- **開発**：コードは、Anthropic 社の生成 AI 開発支援ツール [Claude Code](https://claude.com/claude-code) を使って作成しました。
