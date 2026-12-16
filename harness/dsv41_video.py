"""Bounded local media inspection and timestamped JPEG sampling for dsv41."""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Restrict both protocols and demuxers. In particular, don't follow a playlist
# or concat manifest disguised as a local audio or video file.
MEDIA_INPUT_OPTIONS = (
    "-protocol_whitelist", "file", "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg,avi,mpeg,mpegts,asf,flv,mxf,rm,"
    "mp3,wav,flac,aac,aiff,caf,amr,ac3,eac3,wv,ape,w64",
)


class MediaError(ValueError):
    """Preprocessing failed before any request was sent to the model."""


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    video: bool
    audio: bool
    video_index: int = 0
    video_start: float = 0.0
    video_duration: float = 0.0
    audio_start: float = 0.0
    width: int = 0
    height: int = 0
    audio_duration: float = 0.0
    sample_rate: int = 0
    channels: int = 0


def _run(path: Path, binary: str, *args: str) -> subprocess.CompletedProcess:
    if not path.is_file():
        raise MediaError(f"需要本地普通文件：{path}")
    try:
        return subprocess.run([binary, "-v", "error", *args], stdin=subprocess.DEVNULL,
                              capture_output=True, check=True, timeout=20)
    except FileNotFoundError as e:
        raise MediaError(f"未找到 {binary}，请安装 FFmpeg（brew install ffmpeg）") from e
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"{binary} 处理 {path.name} 超时") from e
    except subprocess.CalledProcessError as e:
        detail = e.stderr.decode(errors="replace").strip()[:300]
        raise MediaError(f"{binary} 无法处理 {path.name}：{detail or e.returncode}") from e


def probe(path: Path) -> MediaInfo:
    """Inspect container and stream timing without enumerating packets or frames."""
    result = _run(path, "ffprobe", *MEDIA_INPUT_OPTIONS, "-max_streams", "64", "-show_entries",
                  "format=start_time,duration:stream=index,codec_type,width,height,start_time,duration,sample_rate,channels:"
                  "stream_disposition=attached_pic,default", "-of", "json", str(path.absolute()))
    meta = json.loads(result.stdout)
    fmt, streams = meta.get("format", {}), meta.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    video = max(videos, key=lambda s: s.get("disposition", {}).get("default", 0), default={})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    if not video and not audio:
        raise MediaError(f"{path.name} 中没有可用的视频或音频轨道")
    start = float(fmt.get("start_time", 0))
    video_start = max(0.0, float(video.get("start_time", start)) - start)
    audio_start = max(0.0, float(audio.get("start_time", start)) - start)
    video_duration = float(video.get("duration", 0))
    audio_duration = float(audio.get("duration", 0))
    duration = float(fmt.get("duration", 0)) or max(video_start + video_duration, audio_start + audio_duration)
    if video and not video_duration:
        video_duration = max(0.0, duration - video_start)
    return MediaInfo(
        duration=duration, video=bool(video), audio=bool(audio), video_index=video.get("index", 0),
        video_start=video_start, video_duration=video_duration, width=video.get("width", 0), height=video.get("height", 0),
        audio_start=audio_start, audio_duration=audio_duration, sample_rate=int(audio.get("sample_rate", 0)),
        channels=audio.get("channels", 0),
    )


def _sample(path: Path, index: int, target: float) -> tuple[float, bytes] | None:
    # Seek on the input. Only the target's keyframe interval needs decoding.
    # -copyts + -start_at_zero retains PTS relative to the container's origin.
    # Fit the display aspect ratio (dar) inside both the source and 768x768.
    seek = ("-ss", f"{target:.6f}") if target > 0 else ()
    result = _run(path, "ffmpeg", "-copyts", "-start_at_zero", *seek,
                  *MEDIA_INPUT_OPTIONS, "-threads", "2", "-i", str(path.absolute()),
                  "-map", f"0:{index}", "-frames:v", "1", "-fps_mode", "passthrough",
                  "-filter_threads", "1", "-vf",
                  "scale=w='max(1,round(min(min(768,iw),min(768,ih)*dar)))':"
                  "h='max(1,round(min(min(768,ih),min(768,iw)/dar)))':out_range=full,setsar=1",
                  "-enc_time_base", "demux", "-stats_enc_pre", "pipe:2", "-stats_enc_pre_fmt", "dsv41:{pts}:{tb}",
                  "-threads", "1", "-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "3", "-f", "image2pipe", "pipe:1")
    if not result.stdout:
        return None  # A seek into the last frame's display interval can reach EOF.
    # The first decoded frame after a seek can be much later on variable-FPS video.
    stamp = re.search(rb"^dsv41:(-?\d+):(\d+)/(\d+)$", result.stderr, re.MULTILINE)
    if not stamp or not result.stdout.startswith(b"\xff\xd8"):
        raise MediaError(f"无法提取 {path.name} 在 {target:.2f}s 附近的画面及时间戳")
    pts, numerator, denominator = map(int, stamp.groups())
    return pts * numerator / denominator, result.stdout


def sample_frames(path: Path, info: MediaInfo, limit: int) -> list[tuple[float, bytes]]:
    """One sample per time bin, capped across the entire video rather than truncating its tail."""
    if not info.video or limit <= 0:
        return []
    span = info.video_duration or info.duration
    count = min(limit, max(2, math.ceil(span / 5))) if span else 1
    frames = {}
    for i in range(count):
        target = info.video_start + span * (i + 0.5) / count
        frame = _sample(path, info.video_index, target)
        if frame:
            frames[frame[0]] = frame[1]
    if len(frames) < count and info.video_start not in frames:
        # Very short videos and sparse slideshows can otherwise miss the first frame.
        frame = _sample(path, info.video_index, 0)
        if frame:
            frames[frame[0]] = frame[1]
    if not frames:
        raise MediaError(f"未能从 {path.name} 解码出视频画面")
    return sorted(frames.items())
