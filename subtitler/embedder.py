import subprocess
import sys
from pathlib import Path


def embed_soft(video_path: str, srt_path: str, output_path: str):
    """Embed subtitles as a soft (switchable) track in MP4."""
    _run_ffmpeg([
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", srt_path,
        "-c", "copy",
        "-c:s", "mov_text",
        "-metadata:s:s:0", "language=zho",
        output_path,
    ], "软字幕嵌入")


def embed_hard(video_path: str, srt_path: str, output_path: str):
    """Burn subtitles directly into the video frames."""
    # Escape path for ffmpeg subtitles filter (Windows needs special handling)
    srt_escaped = str(Path(srt_path).as_posix()).replace(":", "\\:")
    _run_ffmpeg([
        "ffmpeg", "-y",
        "-i", video_path,
        "-vf", f"subtitles='{srt_escaped}'",
        output_path,
    ], "硬字幕烧录")


def _run_ffmpeg(cmd: list[str], label: str):
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"{label}失败\nffmpeg stderr:\n{e.stderr}"
        ) from e
