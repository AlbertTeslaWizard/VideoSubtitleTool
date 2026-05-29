import argparse
import os
import sys
from pathlib import Path

from .wizard import run as run_wizard
from .extractor import extract_audio
from .transcriber import transcribe
from .translator import translate
from .srt import (
    BURN_SUBTITLE_CHOICES,
    SUBTITLE_COLOR_CHOICES,
    burn_output_suffix,
    write_burn_subtitles,
    write_srt,
)
from .embedder import embed_soft, embed_hard
from .progress import PipelineProgress


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subtool",
        description="AI 字幕生成工具 — 给视频配上中文字幕",
    )
    parser.add_argument(
        "video", nargs="?", default=None,
        help="视频文件路径（不传则进入引导模式）",
    )
    parser.add_argument(
        "-m", "--model", default="medium",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper 模型大小 (默认 medium)",
    )
    parser.add_argument(
        "--device", default=None,
        choices=["cuda", "cpu", "auto"],
        help="Whisper 推理设备 (默认 cuda；可用环境变量 SUBTITLER_WHISPER_DEVICE 覆盖)",
    )
    parser.add_argument(
        "--compute-type", default=None,
        choices=["auto", "default", "float16", "float32", "int8", "int8_float16", "int8_float32", "int16"],
        help="Whisper 计算精度 (GPU 默认 float16；显存不足可用 int8_float16)",
    )
    parser.add_argument(
        "--src-lang", default="ja",
        help="视频中的语言代码 (默认 ja)",
    )
    parser.add_argument(
        "--tgt-lang", default="zh",
        help="目标语言 (默认 zh)",
    )
    parser.add_argument(
        "-o", "--output", default="./output",
        help="输出目录 (默认 ./output)",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="DeepSeek API Key (也可用环境变量 DEEPSEEK_API_KEY)",
    )
    parser.add_argument(
        "--hard-sub", action="store_true",
        help="烧录硬字幕到视频",
    )
    parser.add_argument(
        "--burn-subtitles", default="target",
        choices=BURN_SUBTITLE_CHOICES,
        help="硬字幕烧录内容: source=原文, target=译文, bilingual=双语 (默认 target)",
    )
    parser.add_argument(
        "--source-color", default="default",
        choices=SUBTITLE_COLOR_CHOICES,
        help="硬字幕原文颜色 (默认 default)",
    )
    parser.add_argument(
        "--target-color", default="default",
        choices=SUBTITLE_COLOR_CHOICES,
        help="硬字幕译文颜色 (默认 default)",
    )
    parser.add_argument(
        "--no-embed", action="store_true",
        help="只生成 SRT，不嵌入视频",
    )
    parser.add_argument(
        "--srt-only", action="store_true",
        help="只输出 SRT 字幕文件",
    )
    return parser


def run_direct(video_path: str, args: argparse.Namespace):
    # API key resolution
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        print("  [X] 请提供 DeepSeek API Key")
        print("  方式1: 设置环境变量 DEEPSEEK_API_KEY")
        print("  方式2: 使用 --api-key 参数")
        print("  注册: https://platform.deepseek.com")
        sys.exit(1)

    video_name = Path(video_path).stem
    Path(args.output).mkdir(parents=True, exist_ok=True)

    # 1. Extract audio
    print("  [1/4] 提取音频...")
    try:
        audio_path = extract_audio(video_path, args.output)
    except RuntimeError as e:
        print(f"\n  [X] {e}")
        sys.exit(1)

    # 2. Transcribe
    print(f"  [2/4] 语音识别 (模型: {args.model})...")
    try:
        with PipelineProgress() as progress:
            segments = transcribe(
                str(audio_path),
                model_size=args.model,
                language=args.src_lang,
                progress_callback=progress,
                device=args.device,
                compute_type=args.compute_type,
            )
        print(f"  [OK] 共 {len(segments)} 段")
    except Exception as e:
        print(f"\n  [X] 语音识别失败: {e}")
        sys.exit(1)

    # 3. Translate
    print(f"  [3/4] 翻译中...")
    try:
        with PipelineProgress() as progress:
            segments = translate(
                segments,
                api_key=api_key,
                progress_callback=progress,
            )
        translated = sum(1 for s in segments if s.text_zh)
        print(f"  [OK] {translated}/{len(segments)} 段已翻译")
    except Exception as e:
        print(f"\n  [X] 翻译失败: {e}")
        sys.exit(1)

    # 4. Output
    srt_path = f"{args.output}/{video_name}.srt"
    src_srt_path = f"{args.output}/{video_name}_{args.src_lang}.srt"
    write_srt(segments, src_srt_path, use_zh=False)
    print(f"  [OK] 原文 SRT 字幕: {src_srt_path}")
    write_srt(segments, srt_path, use_zh=True)
    print(f"  [OK] 中文字幕: {srt_path}")

    if args.srt_only:
        print("\n  完成!\n")
        return

    if not args.no_embed:
        if args.hard_sub:
            suffix = burn_output_suffix(args.burn_subtitles, args.src_lang, args.tgt_lang)
            burn_subtitle_path = write_burn_subtitles(
                segments,
                f"{args.output}/{video_name}_{suffix}_burn",
                content=args.burn_subtitles,
                source_color=args.source_color,
                target_color=args.target_color,
            )
            hard_path = f"{args.output}/{video_name}_{suffix}.mp4"
            print(f"  [OK] 烧录用字幕: {burn_subtitle_path}")
            embed_hard(video_path, burn_subtitle_path, hard_path)
            print(f"  [OK] 硬字幕视频: {hard_path}")
        else:
            soft_path = f"{args.output}/{video_name}_soft.mp4"
            embed_soft(video_path, srt_path, soft_path)
            print(f"  [OK] 软字幕视频: {soft_path}")

    print(f"\n  完成!\n")


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.video is None:
        run_wizard()
    else:
        run_direct(args.video, args)
