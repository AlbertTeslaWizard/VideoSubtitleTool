# Video Subtitle Tool

一个基于 `faster-whisper` 和 DeepSeek 的视频字幕生成工具。它可以从视频中提取音频、识别语音、翻译字幕，并输出原文/中文字幕 SRT 文件，也可以生成软字幕或硬字幕视频。

Video Subtitle Tool is a Python command-line utility for generating subtitles from videos. It extracts audio with FFmpeg, transcribes speech with `faster-whisper`, translates subtitles through DeepSeek, and exports SRT files plus optional soft-subtitle or hard-subtitle videos.

## 功能 / Features

- 交互式引导模式：不带参数运行即可按步骤选择视频、模型、设备、语言和输出方式。
- 命令行批处理模式：适合脚本化处理单个视频文件。
- Whisper 语音识别：支持 `tiny`、`base`、`small`、`medium`、`large` 模型。
- DeepSeek 翻译：默认适配日语到中文字幕，也可通过语言参数调整。
- 输出原文 SRT 和译文 SRT。
- 可选生成 MP4 软字幕轨道。
- 可选烧录硬字幕，支持原文、译文或双语字幕。
- 支持 NVIDIA CUDA GPU 推理，并提供 CPU fallback。

English:

- Interactive wizard mode when no video path is provided.
- Direct CLI mode for scriptable processing.
- Whisper transcription with `tiny`, `base`, `small`, `medium`, and `large` models.
- DeepSeek-powered translation, optimized for Japanese-to-Chinese subtitles by default.
- Source-language and translated SRT output.
- Optional MP4 soft subtitle track.
- Optional hard subtitle burning with source, target, or bilingual subtitles.
- NVIDIA CUDA GPU inference support with CPU fallback.

## 工作流程 / Pipeline

```text
Video file
  -> ffmpeg extracts WAV audio
  -> faster-whisper transcribes speech
  -> DeepSeek translates subtitles
  -> SRT files are written
  -> optional soft/hard subtitle video is generated
```

## 环境要求 / Requirements

- Python 3.10+ 推荐。
- `ffmpeg` 和 `ffprobe`，并确保它们在系统 `PATH` 中。
- DeepSeek API Key。
- 首次运行会下载 Whisper 模型，需要可访问 Hugging Face 或配置可用镜像。
- 可选：NVIDIA GPU、CUDA 12.x、cuDNN 9，用于 GPU 加速。

English:

- Python 3.10+ is recommended.
- `ffmpeg` and `ffprobe` must be installed and available in `PATH`.
- A DeepSeek API key is required.
- The first run downloads the Whisper model from Hugging Face or a configured mirror.
- Optional NVIDIA GPU acceleration requires CUDA 12.x and cuDNN 9.

## 安装 / Installation

克隆项目并进入目录：

```powershell
git clone [<your-repo-url>](https://github.com/AlbertTeslaWizard/VideoSubtitleTool.git)
cd video_subtitle_tool
```

创建并激活虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

安装基础依赖：

```powershell
python -m pip install -r requirements.txt
```

如果要使用 NVIDIA GPU 推理，可安装 GPU 依赖：

```powershell
python -m pip install -r requirements-gpu.txt
```

GPU 环境更详细的配置说明见 [GPU_SETUP.md](GPU_SETUP.md)。

English:

```powershell
git clone <your-repo-url>
cd video_subtitle_tool
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For optional NVIDIA GPU support:

```powershell
python -m pip install -r requirements-gpu.txt
```

See [GPU_SETUP.md](GPU_SETUP.md) for detailed CUDA setup notes.

## 配置 API Key / API Key

翻译功能需要 DeepSeek API Key。推荐通过环境变量配置：

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
```

也可以在命令行中传入：

```powershell
python main.py .\videos\demo.mp4 --api-key "sk-..."
```

English:

Set your DeepSeek API key with:

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
```

Or pass it directly with `--api-key`.

## 快速开始 / Quick Start

### 交互式模式 / Interactive Mode

不传视频路径时，程序会进入引导模式：

```powershell
python main.py
```

引导模式会依次询问：

- 视频文件路径，或自动扫描当前目录、`downloads/`、`output/`、`videos/`。
- Whisper 模型大小。
- 推理设备：`cuda`、`cpu` 或 `auto`。
- 源语言和目标语言。
- 输出方式：仅 SRT、硬字幕，或两者都生成。
- 输出目录。

English:

Run without arguments to start the guided wizard:

```powershell
python main.py
```

### 命令行模式 / Direct CLI Mode

使用默认设置处理视频：

```powershell
python main.py .\videos\demo.mp4
```

只生成 SRT，不嵌入视频：

```powershell
python main.py .\videos\demo.mp4 --srt-only
```

使用 CPU 推理：

```powershell
python main.py .\videos\demo.mp4 --device cpu
```

使用 GPU 并降低显存占用：

```powershell
python main.py .\videos\demo.mp4 --device cuda --compute-type int8_float16
```

生成双语硬字幕视频：

```powershell
python main.py .\videos\demo.mp4 --hard-sub --burn-subtitles bilingual
```

指定源语言、目标语言和输出目录：

```powershell
python main.py .\videos\demo.mp4 --src-lang ja --tgt-lang zh -o .\output
```

English:

```powershell
python main.py .\videos\demo.mp4
python main.py .\videos\demo.mp4 --srt-only
python main.py .\videos\demo.mp4 --device cpu
python main.py .\videos\demo.mp4 --device cuda --compute-type int8_float16
python main.py .\videos\demo.mp4 --hard-sub --burn-subtitles bilingual
```

## 命令行参数 / CLI Options

查看完整帮助：

```powershell
python main.py --help
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `video` | 视频文件路径。不传则进入交互式引导模式。 |
| `-m, --model` | Whisper 模型大小：`tiny`、`base`、`small`、`medium`、`large`。默认 `medium`。 |
| `--device` | 推理设备：`cuda`、`cpu`、`auto`。默认 `cuda`。 |
| `--compute-type` | 推理精度：`auto`、`default`、`float16`、`float32`、`int8`、`int8_float16`、`int8_float32`、`int16`。 |
| `--src-lang` | 视频源语言代码。默认 `ja`。 |
| `--tgt-lang` | 目标语言代码。默认 `zh`。 |
| `-o, --output` | 输出目录。默认 `./output`。 |
| `--api-key` | DeepSeek API Key。也可使用环境变量 `DEEPSEEK_API_KEY`。 |
| `--hard-sub` | 将字幕烧录进视频画面。 |
| `--burn-subtitles` | 硬字幕内容：`source` 原文、`target` 译文、`bilingual` 双语。默认 `target`。 |
| `--source-color` | 硬字幕原文颜色：`default`、`white`、`yellow`、`cyan`、`green`、`blue`、`red`、`gray`。 |
| `--target-color` | 硬字幕译文颜色：同上。 |
| `--no-embed` | 只生成 SRT，不嵌入视频。 |
| `--srt-only` | 只输出 SRT 字幕文件。 |

English summary:

| Option | Description |
| --- | --- |
| `video` | Input video path. If omitted, the wizard starts. |
| `--model` | Whisper model size. Defaults to `medium`. |
| `--device` | Inference device: `cuda`, `cpu`, or `auto`. |
| `--compute-type` | Whisper/CTranslate2 compute type. |
| `--src-lang` | Source language code. Defaults to `ja`. |
| `--tgt-lang` | Target language code. Defaults to `zh`. |
| `--output` | Output directory. Defaults to `./output`. |
| `--api-key` | DeepSeek API key. |
| `--hard-sub` | Burn subtitles into the video. |
| `--burn-subtitles` | Burn `source`, `target`, or `bilingual` subtitles. |
| `--no-embed`, `--srt-only` | Generate subtitle files without video embedding. |

## 输出文件 / Output Files

假设输入文件为 `demo.mp4`，默认输出目录为 `./output`，可能生成：

| 文件 | 说明 |
| --- | --- |
| `demo_audio.wav` | 从视频提取的临时音频文件。 |
| `demo_ja.srt` | 原文字幕文件，默认源语言为日语。 |
| `demo.srt` | 翻译后的中文字幕文件。 |
| `demo_soft.mp4` | 带可切换软字幕轨道的视频。 |
| `demo_zh.mp4` | 烧录译文硬字幕后的视频。 |
| `demo_bilingual.mp4` | 烧录双语硬字幕后的视频。 |
| `demo_*_burn.srt` 或 `demo_*_burn.ass` | 用于硬字幕烧录的字幕文件。 |

English:

For an input file named `demo.mp4`, outputs are written to `./output` by default. The tool may generate extracted audio, source SRT, translated SRT, soft-subtitle MP4, hard-subtitle MP4, and burn-ready SRT/ASS files.

## GPU 使用说明 / GPU Notes

项目默认优先使用 NVIDIA GPU：

```powershell
python main.py .\videos\demo.mp4 --device cuda --compute-type float16
```

如果显存不足：

```powershell
python main.py .\videos\demo.mp4 --device cuda --compute-type int8_float16
```

如果没有可用 GPU：

```powershell
python main.py .\videos\demo.mp4 --device cpu
```

也可以通过环境变量设置默认推理方式：

```powershell
$env:SUBTITLER_WHISPER_DEVICE = "cuda"
$env:SUBTITLER_WHISPER_COMPUTE_TYPE = "float16"
```

CUDA/cuDNN 安装、DLL 检查和 Windows 相关问题见 [GPU_SETUP.md](GPU_SETUP.md)。

English:

Use `--device cuda` for NVIDIA GPU inference, or `--device cpu` for compatibility. If CUDA DLLs are missing or GPU memory is limited, see [GPU_SETUP.md](GPU_SETUP.md).

## 模型下载 / Model Download

首次运行时会下载对应的 faster-whisper 模型。代码默认使用 `https://hf-mirror.com` 作为 Hugging Face endpoint，如果不可达会尝试回退到 `https://huggingface.co`。

如果匿名下载速度较慢，可以设置 Hugging Face Token：

```powershell
$env:HF_TOKEN = "hf_..."
```

如果网络需要代理：

```powershell
$env:HTTP_PROXY = "http://127.0.0.1:7890"
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
```

English:

The first run downloads the selected faster-whisper model. You can set `HF_TOKEN`, `HTTP_PROXY`, and `HTTPS_PROXY` if needed.

## 常见问题 / Troubleshooting

### 找不到 ffmpeg

错误信息中出现 `未找到 ffmpeg` 时，请安装 FFmpeg，并确保 `ffmpeg` 和 `ffprobe` 可以在新的 PowerShell 中直接运行。

```powershell
ffmpeg -version
ffprobe -version
```

### 未提供 DeepSeek API Key

请设置环境变量：

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
```

或者在命令中使用 `--api-key`。

### CUDA GPU 推理失败

先检查：

```powershell
nvidia-smi
where cublas64_12.dll
where cudnn_ops64_9.dll
```

如果 CUDA 环境尚未配置好，可临时使用 CPU：

```powershell
python main.py .\videos\demo.mp4 --device cpu
```

### 显存不足

尝试使用更小的模型或更低显存的计算类型：

```powershell
python main.py .\videos\demo.mp4 -m small --device cuda --compute-type int8_float16
```

### 模型下载失败

检查网络、代理、Hugging Face Token，或稍后重试：

```powershell
$env:HF_TOKEN = "hf_..."
$env:HTTP_PROXY = "http://127.0.0.1:7890"
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
```

English:

- Install FFmpeg if audio extraction fails.
- Set `DEEPSEEK_API_KEY` if translation cannot start.
- Use `--device cpu` if CUDA is not available.
- Use a smaller model or `--compute-type int8_float16` if GPU memory is limited.
- Configure `HF_TOKEN` or proxy variables if model download fails.

## 项目结构 / Project Structure

```text
.
├── main.py                 # CLI entrypoint
├── requirements.txt        # Base Python dependencies
├── requirements-gpu.txt    # Optional NVIDIA GPU runtime dependencies
├── GPU_SETUP.md            # Detailed Windows NVIDIA GPU setup guide
└── subtitler/
    ├── cli.py              # Argument parsing and direct mode
    ├── wizard.py           # Interactive wizard mode
    ├── extractor.py        # FFmpeg audio extraction and video info
    ├── transcriber.py      # faster-whisper transcription
    ├── translator.py       # DeepSeek translation
    ├── srt.py              # SRT/ASS subtitle writing
    └── embedder.py         # Soft/hard subtitle embedding
```

## 许可 / License

本项目使用 [MIT License](LICENSE) 开源。

English:

This project is released under the [MIT License](LICENSE).
