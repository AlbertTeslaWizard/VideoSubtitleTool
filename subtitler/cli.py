import argparse
import os
import sys
from pathlib import Path

from .wizard import run as run_wizard
from .extractor import extract_audio, get_video_size
from .transcriber import transcribe
from .translator import translate
from .srt import (
    BURN_SUBTITLE_CHOICES,
    RealtimeSrtWriter,
    SUBTITLE_COLOR_CHOICES,
    burn_output_suffix,
    parse_srt,
    write_burn_subtitles,
    write_srt,
)
from .embedder import embed_soft, embed_hard
from .progress import PipelineProgress

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".wma"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subtool",
        description="AI 字幕生成工具 — 给视频配上中文字幕",
    )
    parser.add_argument(
        "video", nargs="?", default=None,
        help="视频文件路径（也可传音频或 SRT；不传则进入引导模式）",
    )
    parser.add_argument(
        "--audio-input",
        default=None,
        help="复用已有音频文件，跳过视频音频提取",
    )
    parser.add_argument(
        "--from-srt",
        default=None,
        help="复用已有原文 SRT，跳过音频提取和语音识别",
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


def run_direct(video_path: str | None, args: argparse.Namespace):
    video_path = _infer_reuse_input(video_path, args)
    if args.audio_input and args.from_srt:
        print("  [X] --audio-input 和 --from-srt 不能同时使用")
        sys.exit(1)

    if args.hard_sub and not video_path:
        print("  [X] --hard-sub 需要同时提供视频文件路径")
        sys.exit(1)

    # API key resolution
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        print("  [X] 请提供 DeepSeek API Key")
        print("  方式1: 设置环境变量 DEEPSEEK_API_KEY")
        print("  方式2: 使用 --api-key 参数")
        print("  注册: https://platform.deepseek.com")
        sys.exit(1)

    video_name = _output_video_name(video_path, args)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    srt_path = output_dir / f"{video_name}.srt"
    src_srt_path = output_dir / f"{video_name}_{args.src_lang}.srt"

    if args.from_srt:
        segments = _load_source_srt(args.from_srt)
        if not _same_path(args.from_srt, src_srt_path):
            write_srt(segments, str(src_srt_path), use_zh=False)
            print(f"  [OK] 原文 SRT 字幕: {src_srt_path}")
    else:
        audio_path = _resolve_audio_path(video_path, args)
        segments = _transcribe_audio(audio_path, args, src_srt_path)
        try:
            write_srt(segments, str(src_srt_path), use_zh=False)
            print(f"  [OK] 原文 SRT 字幕: {src_srt_path}")
        except Exception as e:
            print(f"\n  [X] 原文字幕写入失败: {e}")
            sys.exit(1)

    # 3. Translate
    print(f"  [3/4] 翻译中...")
    try:
        with PipelineProgress() as progress:
            segments = translate(
                segments,
                api_key=api_key,
                source_language=args.src_lang,
                target_language=args.tgt_lang,
                progress_callback=progress,
            )
        translated = sum(1 for s in segments if s.text_zh)
        print(f"  [OK] {translated}/{len(segments)} 段已翻译")
    except Exception as e:
        print(f"\n  [X] 翻译失败: {e}")
        print(f"  [i] 原文 SRT 已保留: {src_srt_path}")
        sys.exit(1)

    # 4. Output
    write_srt(segments, str(srt_path), use_zh=True)
    print(f"  [OK] 中文字幕: {srt_path}")

    if args.srt_only:
        print("\n  完成!\n")
        return

    if not args.no_embed:
        if not video_path:
            print("  [i] 未提供视频路径，跳过视频嵌入")
            print(f"\n  完成!\n")
            return
        if args.hard_sub:
            suffix = burn_output_suffix(args.burn_subtitles, args.src_lang, args.tgt_lang)
            burn_subtitle_path = write_burn_subtitles(
                segments,
                f"{args.output}/{video_name}_{suffix}_burn",
                content=args.burn_subtitles,
                source_color=args.source_color,
                target_color=args.target_color,
                video_size=get_video_size(video_path),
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


def _infer_reuse_input(video_path: str | None, args: argparse.Namespace) -> str | None:
    if not video_path or args.audio_input or args.from_srt:
        return video_path

    suffix = Path(video_path).suffix.lower()
    if suffix in AUDIO_EXTS:
        args.audio_input = video_path
        return None
    if suffix == ".srt":
        args.from_srt = video_path
        return None
    return video_path


def _output_video_name(video_path: str | None, args: argparse.Namespace) -> str:
    if video_path:
        return Path(video_path).stem

    if args.from_srt:
        stem = Path(args.from_srt).stem
        src_suffix = f"_{args.src_lang}"
        return stem[:-len(src_suffix)] if stem.endswith(src_suffix) else stem

    if args.audio_input:
        stem = Path(args.audio_input).stem
        return stem[:-len("_audio")] if stem.endswith("_audio") else stem

    print("  [X] 请提供视频文件，或使用 --audio-input / --from-srt")
    sys.exit(1)


def _load_source_srt(path: str) -> list:
    srt_path = Path(path)
    if not srt_path.exists():
        print(f"  [X] 原文 SRT 不存在: {path}")
        sys.exit(1)

    print(f"  [1/4] 读取已有原文 SRT: {srt_path}")
    try:
        segments = parse_srt(str(srt_path))
    except Exception as e:
        print(f"\n  [X] 原文 SRT 读取失败: {e}")
        sys.exit(1)

    if not segments:
        print(f"  [X] 原文 SRT 没有可翻译的字幕段: {path}")
        sys.exit(1)
    print(f"  [OK] 已读取 {len(segments)} 段，跳过音频提取和语音识别")
    return segments


def _resolve_audio_path(video_path: str | None, args: argparse.Namespace) -> Path:
    if args.audio_input:
        audio_path = Path(args.audio_input)
        if not audio_path.exists():
            print(f"  [X] 音频文件不存在: {audio_path}")
            sys.exit(1)
        print(f"  [1/4] 使用已有音频: {audio_path}")
        return audio_path

    if not video_path:
        print("  [X] 请提供视频文件，或使用 --audio-input / --from-srt")
        sys.exit(1)

    print("  [1/4] 提取音频...")
    try:
        audio_path = extract_audio(video_path, args.output)
    except RuntimeError as e:
        print(f"\n  [X] {e}")
        sys.exit(1)
    return audio_path


def _transcribe_audio(audio_path: Path, args: argparse.Namespace, src_srt_path: Path) -> list:
    print(f"  [2/4] 语音识别 (模型: {args.model})...")
    print(f"  [*] 原文字幕实时保存: {src_srt_path}")
    try:
        with PipelineProgress() as progress:
            with RealtimeSrtWriter(str(src_srt_path), use_zh=False) as realtime_srt:
                segments = transcribe(
                    str(audio_path),
                    model_size=args.model,
                    language=args.src_lang,
                    progress_callback=progress,
                    segment_callback=realtime_srt.write,
                    device=args.device,
                    compute_type=args.compute_type,
                )
        print(f"  [OK] 共 {len(segments)} 段")
        return segments
    except Exception as e:
        print(f"\n  [X] 语音识别失败: {e}")
        print(f"  [i] 已识别的原文字幕已保留: {src_srt_path}")
        sys.exit(1)


def _same_path(left: str | Path, right: str | Path) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.video is None and not (args.audio_input or args.from_srt):
        run_wizard()
    else:
        run_direct(args.video, args)
