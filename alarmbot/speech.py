# SPDX-License-Identifier: AGPL-3.0-or-later
"""タレットの発話 ("You should run").

- config の speech.audio_file (mp3 / wav) の音声を使う (ffmpeg で WAV に変換してキャッシュ)
- ファイルが無いときは音声なしで動く (吹き出しの文字とうなずきだけになる)
- タレットが複数ある場合は、再生速度を変えて声の高さを変えられる (リサンプリング)
- SpeechScheduler がシミュレーション時刻で「どのタレットがいつ話すか」を決める
    live   モード: winsound で非同期再生
    record モード: 発話イベントを記録し、動画の音声トラックに合成する
"""
from __future__ import annotations

import hashlib
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if sw == 1:
        x = (x - 128) / 128
    else:
        x /= float(np.iinfo(dtype).max)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def write_wav(path: Path, x: np.ndarray, sr: int):
    y = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(y.tobytes())


def _trim(x: np.ndarray, sr: int, thr: float = 0.01) -> np.ndarray:
    idx = np.where(np.abs(x) > thr)[0]
    if idx.size == 0:
        return x
    a = max(0, idx[0] - int(0.01 * sr))
    b = min(len(x), idx[-1] + int(0.03 * sr))
    return x[a:b]


def pitch_shift(x: np.ndarray, factor: float) -> np.ndarray:
    """再生速度を factor 倍にして声を高く (factor > 1) / 低く (factor < 1) する."""
    n = max(1, int(len(x) / factor))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


@dataclass
class Voice:
    samples: np.ndarray
    sr: int
    path: Path | None   # live 再生用の WAV (音声なしのときは None)
    silent: bool = False

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sr


def load_audio_file(src: Path, cache_dir: Path) -> tuple[np.ndarray, int]:
    """mp3 などを ffmpeg で 44.1 kHz モノラル WAV に変換して読み込む."""
    import subprocess

    import imageio_ffmpeg
    cache_dir.mkdir(parents=True, exist_ok=True)
    st = src.stat()
    key = hashlib.md5(f"{src.resolve()}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()[:10]
    wav = cache_dir / f"file_{key}.wav"
    if not wav.exists():
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
                        "-ac", "1", "-ar", "44100", "-sample_fmt", "s16", str(wav)], check=True)
    x, sr = _read_wav(wav)
    x = _trim(x, sr, thr=0.005)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.95:
        x = x / peak * 0.95
    return x, sr


def build_voices(speech_cfg: dict, n_turrets: int, cache_dir: Path, root: Path | None = None) -> list[Voice]:
    src = speech_cfg.get("audio_file")
    src_path = Path(src) if src else None
    if src_path is not None and not src_path.is_absolute() and root is not None:
        src_path = root / src_path
    if src_path is not None and src_path.exists():
        base, sr = load_audio_file(src_path, cache_dir)
        print(f"[音声] {src_path.name} を使用します ({len(base) / sr:.2f} 秒)")
    else:
        # 音声なし: 発話のタイミング (吹き出し・うなずき) だけを 1 秒単位で作る
        print(f"[音声] 音声ファイルが見つからないため、音声なしで動かします ({src})")
        sr = 44100
        return [Voice(np.zeros(sr, dtype=np.float32), sr, None, silent=True) for _ in range(n_turrets)]
    factors = list(speech_cfg.get("pitch_factors", [1.0]))
    voices = []
    for i in range(n_turrets):
        f = factors[i % len(factors)]
        y = pitch_shift(base, f)
        p = cache_dir / f"voice_turret{i}_{f:.2f}.wav"
        write_wav(p, y, sr)
        voices.append(Voice(y, sr, p))
    return voices


@dataclass
class SpeechEvent:
    kind: str          # "start" / "stop"
    t: float
    turret: int


class SpeechScheduler:
    """ALERT 中、起動中のタレットが順番に「You should run」を繰り返す."""

    def __init__(self, voices: list[Voice], active: list[int], gap: float):
        self.voices = voices
        self.active = active
        self.gap = gap
        self.speaking: int | None = None
        self.speak_start = 0.0
        self.speak_end = 0.0
        self.next_time = 0.0
        self.rr = 0
        self.count = [0] * len(voices)
        self.pending: list[SpeechEvent] = []

    def update(self, t: float, alert: bool):
        if self.speaking is not None:
            if not alert:                              # 範囲外 → 即座に発話停止
                self.pending.append(SpeechEvent("stop", t, self.speaking))
                self.speaking = None
            elif t >= self.speak_end:
                self.speaking = None
                self.next_time = t + self.gap
        if alert and self.speaking is None and self.active and t >= self.next_time:
            i = self.active[self.rr % len(self.active)]
            self.rr += 1
            self.speaking = i
            self.speak_start = t
            self.speak_end = t + self.voices[i].duration
            self.count[i] += 1
            self.pending.append(SpeechEvent("start", t, i))
        if not alert:
            self.rr = 0
            self.next_time = 0.0

    def drain(self) -> list[SpeechEvent]:
        ev, self.pending = self.pending, []
        return ev


class LivePlayer:
    """winsound による非同期再生 (Windows 専用)."""

    def __init__(self, voices: list[Voice]):
        import winsound
        self.ws = winsound
        self.voices = voices

    def handle(self, ev: SpeechEvent):
        if self.voices[ev.turret].silent:
            return
        if ev.kind == "start":
            self.ws.PlaySound(str(self.voices[ev.turret].path),
                              self.ws.SND_FILENAME | self.ws.SND_ASYNC | self.ws.SND_NODEFAULT)
        else:
            self.ws.PlaySound(None, 0)

    def stop(self):
        self.ws.PlaySound(None, 0)


class AudioTrack:
    """record モード: 発話イベントからモノラル音声トラックを組み立てる."""

    def __init__(self, voices: list[Voice], duration: float):
        self.voices = voices
        self.sr = voices[0].sr if voices else 22050
        self.buf = np.zeros(int(duration * self.sr) + self.sr, dtype=np.float32)
        self.cur: tuple[int, int] | None = None   # (turret, start sample)

    def _ensure(self, n: int):
        """live 録画では長さが事前に分からないので、足りなければ伸ばす."""
        if n > len(self.buf):
            self.buf = np.concatenate([self.buf, np.zeros(max(n - len(self.buf), 30 * self.sr), np.float32)])

    def trim(self, duration: float):
        self.buf = self.buf[: int(duration * self.sr)]

    def handle(self, ev: SpeechEvent):
        if ev.kind == "start":
            v = self.voices[ev.turret]
            s = int(ev.t * self.sr)
            self._ensure(s + len(v.samples) + 1)
            seg = v.samples[: max(0, len(self.buf) - s)]
            self.buf[s:s + len(seg)] += seg
            self.cur = (ev.turret, s)
        elif self.cur is not None:
            # 停止時刻以降を 20 ms でフェードアウトして消す
            s = int(ev.t * self.sr)
            _, s0 = self.cur
            end = s0 + len(self.voices[self.cur[0]].samples)
            fade = int(0.02 * self.sr)
            if s < end:
                ramp = np.linspace(1, 0, fade, dtype=np.float32)
                n = min(fade, len(self.buf) - s)
                self.buf[s:s + n] *= ramp[:n]
                self.buf[s + n:end] = 0.0
            self.cur = None

    def save(self, path: Path):
        write_wav(path, self.buf, self.sr)
