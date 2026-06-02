import subprocess
import sys
from pathlib import Path


def extract_audio(video_path: str, output_dir: str) -> Path:
    video = Path(video_path)
    if not video.exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / f"{video.stem}_audio.wav"

    cmd = [
        "ffmpeg", "-y", "-i", str(video),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1",
        str(audio_path)
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"音频提取失败。请确认 ffmpeg 已安装且视频文件完整。\n"
            f"ffmpeg stderr:\n{e.stderr}"
        ) from e
    except FileNotFoundError:
        raise RuntimeError(
            "未找到 ffmpeg。请先安装 ffmpeg 并添加到 PATH。\n"
            "下载地址: https://ffmpeg.org/download.html"
        )

    return audio_path


def get_video_info(video_path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", video_path
    ]
    import json
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        return {"error": "ffprobe 不可用"}
    except subprocess.CalledProcessError:
        return {"error": "无法读取视频信息"}

    data = json.loads(result.stdout)
    fmt = data.get("format", {})
    video_stream = None
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            video_stream = s
            break

    duration = float(fmt.get("duration", 0))
    minutes = int(duration // 60)
    seconds = int(duration % 60)

    return {
        "filename": Path(video_path).name,
        "size_mb": round(float(fmt.get("size", 0)) / (1024 * 1024), 1),
        "duration": f"{minutes}分{seconds}秒",
        "duration_sec": duration,
        "width": video_stream.get("width") if video_stream else None,
        "height": video_stream.get("height") if video_stream else None,
        "resolution": f"{video_stream.get('width', '?')}x{video_stream.get('height', '?')}" if video_stream else "未知",
    }


def get_video_size(video_path: str) -> tuple[int, int] | None:
    info = get_video_info(video_path)
    width = info.get("width")
    height = info.get("height")
    if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
        return width, height
    return None
