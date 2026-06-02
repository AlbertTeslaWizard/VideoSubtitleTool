import os
import sys
import warnings
from pathlib import Path
from typing import Optional
from .srt import Segment

warnings.filterwarnings("ignore", message=".*symlinks.*")

_HF_MIRROR = "https://hf-mirror.com"

MODEL_REPOS = {
    "tiny":   "Systran/faster-whisper-tiny",
    "base":   "Systran/faster-whisper-base",
    "small":  "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large":  "Systran/faster-whisper-large-v3",
}

# faster-whisper medium 包含 6 个文件，共约 1.53 GB
MODEL_FILES = {
    "medium": {
        "config.json":              "config.json",
        "model.bin":                "model.bin",
        "tokenizer.json":           "tokenizer.json",
        "preprocessor_config.json": "preprocessor_config.json",
        "vocabulary.json":          "vocabulary.json",
        "added_tokens.json":        "added_tokens.json",
    },
}

DEFAULT_DEVICE_ENV = "SUBTITLER_WHISPER_DEVICE"
DEFAULT_COMPUTE_TYPE_ENV = "SUBTITLER_WHISPER_COMPUTE_TYPE"
DEFAULT_GPU_DEVICE = "cuda"
DEFAULT_GPU_COMPUTE_TYPE = "float16"
DEFAULT_CPU_COMPUTE_TYPE = "int8"

VALID_DEVICES = {"auto", "cuda", "cpu"}
VALID_COMPUTE_TYPES = {
    "auto",
    "default",
    "float16",
    "float32",
    "int8",
    "int8_float16",
    "int8_float32",
    "int16",
}

_DLL_DIRECTORY_HANDLES = []


def _add_dll_directory(path: str) -> bool:
    """Keep DLL directory handles alive for the lifetime of the process."""
    if not path or not os.path.isdir(path):
        return False

    normalized = os.path.abspath(path)

    path_entries = [
        os.path.abspath(entry)
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry
    ]
    if normalized not in path_entries:
        os.environ["PATH"] = normalized + os.pathsep + os.environ.get("PATH", "")

    for handle_path, _handle in _DLL_DIRECTORY_HANDLES:
        if handle_path == normalized:
            return False

    handle = None
    if hasattr(os, "add_dll_directory"):
        try:
            handle = os.add_dll_directory(normalized)
        except OSError:
            handle = None

    _DLL_DIRECTORY_HANDLES.append((normalized, handle))
    return True


def _register_nvidia_dlls():
    """Register NVIDIA DLL directories so ctranslate2 can find cuBLAS at runtime."""
    import importlib

    added = []

    def add_if_present(path: str):
        if _add_dll_directory(path):
            added.append(path)

    # Official CUDA/cuDNN installers typically expose these roots.
    for key, value in os.environ.items():
        if key == "CUDA_PATH" or key.startswith("CUDA_PATH_V") or key in {"CUDNN_PATH", "CUDNN_HOME"}:
            add_if_present(os.path.join(value, "bin"))

    # Conda CUDA/cuDNN packages place DLLs here.
    for prefix in {sys.prefix, os.environ.get("CONDA_PREFIX", "")}:
        if prefix:
            add_if_present(os.path.join(prefix, "Library", "bin"))

    # Common Windows CUDA Toolkit install roots. Some machines have CUDA installed
    # without CUDA_PATH being exported to new shells.
    cuda_root = os.path.join(
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        "NVIDIA GPU Computing Toolkit",
        "CUDA",
    )
    if os.path.isdir(cuda_root):
        try:
            versions = list(os.scandir(cuda_root))
        except OSError:
            versions = []
        for entry in versions:
            if entry.is_dir():
                add_if_present(os.path.join(entry.path, "bin"))

    # Python NVIDIA wheels use namespace packages such as nvidia/cublas/bin.
    try:
        mod = importlib.import_module("nvidia")
    except ImportError:
        return added

    for base in getattr(mod, "__path__", []):
        try:
            entries = list(os.scandir(base))
        except OSError:
            continue

        for entry in entries:
            if not entry.is_dir():
                continue

            bin_dir = os.path.join(entry.path, "bin")
            try:
                has_dll = os.path.isdir(bin_dir) and any(
                    f.lower().endswith(".dll") for f in os.listdir(bin_dir)
                )
            except OSError:
                has_dll = False

            if has_dll:
                add_if_present(bin_dir)

    return added


def _resolve_runtime(device: Optional[str], compute_type: Optional[str]) -> tuple[str, str]:
    selected_device = (device or os.environ.get(DEFAULT_DEVICE_ENV) or DEFAULT_GPU_DEVICE).strip().lower()
    if selected_device not in VALID_DEVICES:
        raise ValueError(
            f"不支持的推理设备: {selected_device}。可选: {', '.join(sorted(VALID_DEVICES))}"
        )

    selected_compute_type = (
        compute_type or os.environ.get(DEFAULT_COMPUTE_TYPE_ENV) or ""
    ).strip().lower()
    if not selected_compute_type:
        if selected_device == "cuda":
            selected_compute_type = DEFAULT_GPU_COMPUTE_TYPE
        elif selected_device == "cpu":
            selected_compute_type = DEFAULT_CPU_COMPUTE_TYPE
        else:
            selected_compute_type = "auto"

    if selected_compute_type not in VALID_COMPUTE_TYPES:
        raise ValueError(
            f"不支持的 compute_type: {selected_compute_type}。"
            f"可选: {', '.join(sorted(VALID_COMPUTE_TYPES))}"
        )

    return selected_device, selected_compute_type


def _looks_like_cuda_runtime_error(error: Exception) -> bool:
    message = str(error).lower()
    markers = (
        "cublas",
        "cudnn",
        "cuda",
        "cudart",
        "cufft",
        "curand",
        "library",
        ".dll",
    )
    return any(marker in message for marker in markers)


def _cuda_runtime_help(error: Exception, device: str, compute_type: str) -> str:
    return (
        "CUDA GPU 推理环境不可用。\n"
        f"当前配置: device={device}, compute_type={compute_type}\n"
        "\n"
        "已选择 NVIDIA GPU 加速，但 faster-whisper/ctranslate2 没有加载到 CUDA/cuDNN DLL。\n"
        "请在新的 PowerShell 中依次检查:\n"
        "  nvidia-smi\n"
        "  where cublas64_12.dll\n"
        "  where cudnn_ops64_9.dll\n"
        "\n"
        "需要安装并加入 PATH:\n"
        "  1. NVIDIA CUDA 12.x Toolkit，提供 cublas64_12.dll\n"
        "  2. NVIDIA cuDNN 9 for CUDA 12，提供 cudnn*_64_9.dll\n"
        "\n"
        "如果显存不足，可改用: --compute-type int8_float16\n"
        f"临时改用 CPU: --device cpu 或设置 ${DEFAULT_DEVICE_ENV}='cpu'\n"
        f"\n底层错误: {error}"
    )


def transcribe(
    audio_path: str,
    model_size: str = "medium",
    language: str = "ja",
    progress_callback=None,
    segment_callback=None,
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
) -> list[Segment]:
    audio = Path(audio_path)
    if not audio.exists():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    selected_device, selected_compute_type = _resolve_runtime(device, compute_type)
    registered_dirs = _register_nvidia_dlls()
    model_path = _download_model(model_size)

    print(f"  [*] 推理设备: {selected_device}, compute_type: {selected_compute_type}")
    if registered_dirs:
        print(f"  [*] 已注册 NVIDIA DLL 目录: {len(registered_dirs)} 个")

    callback_error = None
    try:
        from faster_whisper import WhisperModel

        model = WhisperModel(
            model_path,
            device=selected_device,
            compute_type=selected_compute_type,
        )
        segments_raw, info = model.transcribe(str(audio), language=language)

        if progress_callback:
            progress_callback("transcribe_start", info.duration)

        segments = []
        for seg in segments_raw:
            segment = Segment(
                start=seg.start,
                end=seg.end,
                text=seg.text.strip(),
            )
            segments.append(segment)
            if segment_callback:
                try:
                    segment_callback(segment, len(segments))
                except Exception as e:
                    callback_error = e
                    raise
            if progress_callback:
                progress_callback("transcribe_progress", seg.end)

        if progress_callback:
            progress_callback("transcribe_done", len(segments))

        return segments
    except Exception as e:
        if callback_error is not None:
            raise
        if selected_device == "cuda" or _looks_like_cuda_runtime_error(e):
            raise RuntimeError(_cuda_runtime_help(e, selected_device, selected_compute_type)) from e
        raise


def _download_model(model_size: str) -> str:
    repo_id = MODEL_REPOS.get(model_size)
    if repo_id is None:
        raise ValueError(f"不支持的模型大小: {model_size}")

    # ---- 镜像站 ----
    mirror = os.environ.get("HF_ENDPOINT", _HF_MIRROR)
    os.environ["HF_ENDPOINT"] = mirror
    print(f"  [*] 镜像站: {mirror}")

    # ---- 连通性检查 ----
    if not _check_mirror(mirror):
        print(f"  [!] 镜像 {mirror} 可能不可达，尝试直连...")
        os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        print(f"  [*] 回退到: https://huggingface.co")

    # ---- HF_TOKEN ----
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        print("  [!] 未设置 HF_TOKEN，匿名下载限速 ~1MB/s")
        print("  [!] PowerShell: $env:HF_TOKEN = 'hf_...'")
        print()

    # ---- 下载 ----
    print(f"  [↓] 下载模型: {model_size} ({repo_id})")
    print(f"      文件大小约 1.5 GB，请耐心等待...")

    from huggingface_hub import snapshot_download

    try:
        local_path = snapshot_download(
            repo_id=repo_id,
            token=token or None,
            max_workers=4,
        )
    except Exception as e:
        raise RuntimeError(
            f"模型下载失败。\n"
            f"如果连接超时，可能需要设置代理:\n"
            f"  $env:HTTP_PROXY = 'http://127.0.0.1:7890'\n"
            f"  $env:HTTPS_PROXY = 'http://127.0.0.1:7890'\n"
            f"错误: {e}"
        )

    print(f"\n  [OK] 模型就绪")
    return local_path


def _check_mirror(endpoint: str, timeout: float = 5.0) -> bool:
    """快速检测镜像是否可达。"""
    import urllib.request
    import urllib.error
    try:
        req = urllib.request.Request(endpoint, method="HEAD")
        urllib.request.urlopen(req, timeout=timeout)
        return True
    except Exception:
        return False
