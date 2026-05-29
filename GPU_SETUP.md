# Windows NVIDIA GPU Setup

This project now defaults faster-whisper to NVIDIA GPU inference:

```powershell
python main.py <video-path> --device cuda --compute-type float16
```

If GPU memory is tight, use:

```powershell
python main.py <video-path> --device cuda --compute-type int8_float16
```

## Required NVIDIA Runtime

faster-whisper uses CTranslate2 for inference. Current CTranslate2 GPU builds require:

- NVIDIA driver visible through `nvidia-smi`
- CUDA 12.x libraries, including `cublas64_12.dll`
- cuDNN 9 for CUDA 12, including `cudnn*_64_9.dll`

Reference: https://github.com/SYSTRAN/faster-whisper#gpu

## Project Install Option

The project includes a GPU requirements file with NVIDIA CUDA 12/cuDNN 9 Python wheels:

```powershell
python -m pip install -r requirements-gpu.txt
```

The code automatically registers DLL directories from installed `nvidia/*/bin` Python packages and prepends them to the current process `PATH` before loading faster-whisper.

If a full install is slow and `nvidia-cublas-cu12` is already installed, install only the missing runtime and cuDNN packages:

```powershell
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple nvidia-cuda-runtime-cu12 "nvidia-cudnn-cu12>=9,<10"
```

With Miniconda, this is another valid option:

```powershell
conda install -c nvidia cuda-runtime=12 cudnn=9
```

## Install Checklist

1. Install or update the NVIDIA display driver.
2. Install NVIDIA CUDA Toolkit 12.x and cuDNN 9 for CUDA 12, or install `requirements-gpu.txt`.
4. Add both CUDA and cuDNN `bin` directories to the Windows `PATH`.
5. Close and reopen PowerShell so the new `PATH` is loaded.

## Verify

Run these in a new PowerShell:

```powershell
nvidia-smi
where cublas64_12.dll
where cudnn_ops64_9.dll
python -m pip show faster-whisper ctranslate2
```

Then run transcription again. While it is running, `nvidia-smi` should show a `python.exe` process using GPU memory.

## Runtime Options

The command line supports:

```powershell
python main.py <video-path> --device cuda --compute-type float16
python main.py <video-path> --device cuda --compute-type int8_float16
python main.py <video-path> --device cpu
```

Environment variables are also supported:

```powershell
$env:SUBTITLER_WHISPER_DEVICE = "cuda"
$env:SUBTITLER_WHISPER_COMPUTE_TYPE = "float16"
```

If CUDA DLLs are still missing, the program prints the exact checks to run instead of only showing the low-level `cublas64_12.dll` error.
