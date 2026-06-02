import os
import sys
from pathlib import Path

from .extractor import extract_audio, get_video_info, get_video_size
from .transcriber import transcribe
from .translator import translate
from .srt import (
    RealtimeSrtWriter,
    SUBTITLE_COLOR_CHOICES,
    SUBTITLE_COLOR_LABELS,
    burn_output_suffix,
    parse_srt,
    write_burn_subtitles,
    write_srt,
)
from .embedder import embed_hard
from .progress import PipelineProgress

WHISPER_MODELS = {
    "1": ("tiny",   "最快，准确度一般 (~1GB 内存)"),
    "2": ("base",   "较快，日常够用 (~1GB 内存)"),
    "3": ("small",  "平衡之选 (~2GB 内存)"),
    "4": ("medium", "推荐，高准确度 (~5GB 内存)"),
    "5": ("large",  "最高准确度 (~10GB 内存)"),
}
WHISPER_DEVICES = {
    "1": ("cuda", "NVIDIA GPU 加速，推荐"),
    "2": ("cpu",  "CPU 运行，较慢但兼容"),
    "3": ("auto", "自动选择"),
}
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv"}
SEARCH_DIRS = [".", "./downloads", "./output", "./videos"]
BURN_CONTENT_OPTIONS = {
    "1": ("bilingual", "双语字幕"),
    "2": ("source", "原文字幕"),
    "3": ("target", "译文字幕"),
}
BURN_CONTENT_LABELS = {value: label for value, label in BURN_CONTENT_OPTIONS.values()}
COLOR_OPTIONS = {
    str(index): (value, SUBTITLE_COLOR_LABELS[value])
    for index, value in enumerate(SUBTITLE_COLOR_CHOICES, 1)
}


def _print_header():
    print()
    print("  ═══════════════════════════════════════")
    print("    AI 字幕生成工具")
    print("    给视频配上中文字幕，简单几步搞定")
    print("  ═══════════════════════════════════════")
    print()


def _prompt(msg: str, default: str = "") -> str:
    prompt_str = f"  ? {msg}"
    if default:
        prompt_str += f" [{default}]"
    prompt_str += ": "
    result = input(prompt_str).strip()
    return result if result else default


def _prompt_yn(msg: str, default: bool = False) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    result = input(f"  ? {msg} {suffix}: ").strip().lower()
    if not result:
        return default
    return result in ("y", "yes")


def _discover_videos() -> list[str]:
    found = []
    for search_dir in SEARCH_DIRS:
        p = Path(search_dir)
        if not p.exists():
            continue
        for f in p.iterdir():
            if f.suffix.lower() in VIDEO_EXTS:
                found.append(str(f.resolve()))
    return found


def _pick_video():
    print("  ? 请输入视频文件路径（直接回车自动扫描）:")
    print()
    user_input = input("  > ").strip()

    if user_input:
        p = Path(user_input)
        if p.exists() and p.suffix.lower() in VIDEO_EXTS:
            return str(p.resolve())
        if p.exists():
            print(f"\n  [!] 文件不是常见视频格式，继续尝试...")
            return str(p.resolve())
        print(f"\n  [X] 文件不存在: {user_input}")
        sys.exit(1)

    # Auto-discover
    print("\n  [Scan] 正在扫描视频文件...")
    videos = _discover_videos()

    if not videos:
        print("\n  [X] 未找到视频文件")
        print("  请将视频放到当前目录或 downloads/ 目录下再试")
        sys.exit(1)

    if len(videos) == 1:
        print(f"\n  [OK] 发现视频: {Path(videos[0]).name}")
        if _prompt_yn("使用此视频?", default=True):
            return videos[0]
        sys.exit(0)

    print("\n  ? 发现多个视频，请选择:")
    for i, v in enumerate(videos, 1):
        print(f"    {i}. {Path(v).name}")
    print()
    while True:
        choice = input(f"  输入数字 (1-{len(videos)}) [1]: ").strip()
        if not choice:
            return videos[0]
        if choice.isdigit() and 1 <= int(choice) <= len(videos):
            return videos[int(choice) - 1]
        print(f"  [!] 请输入 1-{len(videos)}")


def _show_video_info(video_path: str):
    print()
    print("  [Info] 正在获取视频信息...")
    info = get_video_info(video_path)
    if "error" in info:
        print(f"  [!] 无法获取视频信息（不影响继续使用）")
        return

    print()
    print("  ┌" + "─" * 42 + "┐")
    print(f"  │ 文件: {info['filename'][:36]}")
    print(f"  │ 大小: {info['size_mb']} MB")
    print(f"  │ 时长: {info['duration']}")
    print(f"  │ 分辨率: {info['resolution']}")
    print("  └" + "─" * 42 + "┘")
    print()
    return info


def _setup_api_key() -> str:
    # Check environment variable first
    env_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if env_key:
        print(f"  [OK] 已从环境变量读取 DEEPSEEK_API_KEY")
        return env_key

    print()
    print("  ? 翻译需要用到 DeepSeek API")
    print("    在 https://platform.deepseek.com 注册，新用户送 100 万 token")
    print("    也可设置环境变量 DEEPSEEK_API_KEY 跳过此步")
    print()
    print("  ? 请输入 DeepSeek API Key (sk-...):")
    result = input("  > ").strip()
    if result:
        return result

    print("\n  [X] 未输入 API Key，翻译步骤将无法执行")
    print("  可在后续通过环境变量 DEEPSEEK_API_KEY 设置")
    sys.exit(1)


def _choose_model() -> str:
    print()
    print("  ? 请选择语音识别模型 (越大越准确，但需要更多显存/内存):")
    print()
    for key in sorted(WHISPER_MODELS, key=int):
        name, desc = WHISPER_MODELS[key]
        print(f"    {key}. {name:7s} — {desc}")
    print()

    while True:
        choice = input("  输入数字 (1-5) [4]: ").strip()
        if not choice:
            return WHISPER_MODELS["4"][0]
        if choice in WHISPER_MODELS:
            return WHISPER_MODELS[choice][0]
        print("  [!] 请输入 1-5")


def _choose_device() -> str:
    print()
    print("  ? 请选择语音识别推理设备:")
    print()
    for key in sorted(WHISPER_DEVICES, key=int):
        name, desc = WHISPER_DEVICES[key]
        print(f"    {key}. {name:5s} — {desc}")
    print()

    while True:
        choice = input("  输入数字 (1-3) [1]: ").strip()
        if not choice:
            return WHISPER_DEVICES["1"][0]
        if choice in WHISPER_DEVICES:
            return WHISPER_DEVICES[choice][0]
        print("  [!] 请输入 1-3")


def _choose_language() -> tuple[str, str]:
    print()
    src = _prompt("视频中的语言", "日语")
    tgt = _prompt("翻译目标语言", "中文")
    return src, tgt


def _map_lang_code(name: str) -> str:
    m = {"日语": "ja", "中文": "zh", "英语": "en", "韩语": "ko",
         "法语": "fr", "德语": "de", "西班牙语": "es"}
    return m.get(name, name[:2].lower())


def _choose_subtitle_mode() -> str:
    print()
    print("  ? 字幕显示方式:")
    print("    1. 只生成 .srt 字幕文件（用播放器加载，推荐）")
    print("    2. 烧录到视频里（硬字幕，任何播放器都能看）")
    print("    3. 两个都要")
    print()

    while True:
        choice = input("  输入数字 (1-3) [3]: ").strip()
        if not choice or choice == "3":
            return "both"
        if choice == "1":
            return "srt_only"
        if choice == "2":
            return "hard_only"
        print("  [!] 请输入 1-3")


def _choose_burn_settings(mode: str) -> tuple[str, str, str]:
    if mode not in ("hard_only", "both"):
        return "target", "default", "default"

    content = _choose_burn_content()
    source_color = "default"
    target_color = "default"

    if content in ("source", "bilingual"):
        source_color = _choose_subtitle_color("原文字幕")
    if content in ("target", "bilingual"):
        target_color = _choose_subtitle_color("译文字幕")

    return content, source_color, target_color


def _choose_burn_content() -> str:
    print()
    print("  ? 烧录哪种字幕内容:")
    print("    1. 双语字幕（原文 + 译文）")
    print("    2. 原文字幕")
    print("    3. 译文字幕")
    print()

    while True:
        choice = input("  输入数字 (1-3) [1]: ").strip()
        if not choice:
            return BURN_CONTENT_OPTIONS["1"][0]
        if choice in BURN_CONTENT_OPTIONS:
            return BURN_CONTENT_OPTIONS[choice][0]
        print("  [!] 请输入 1-3")


def _choose_subtitle_color(label: str) -> str:
    print()
    print(f"  ? 请选择{label}颜色:")
    for key in sorted(COLOR_OPTIONS, key=int):
        _, color_label = COLOR_OPTIONS[key]
        print(f"    {key}. {color_label}")
    print()

    while True:
        choice = input(f"  输入数字 (1-{len(COLOR_OPTIONS)}) [1]: ").strip()
        if not choice:
            return COLOR_OPTIONS["1"][0]
        if choice in COLOR_OPTIONS:
            return COLOR_OPTIONS[choice][0]
        print(f"  [!] 请输入 1-{len(COLOR_OPTIONS)}")


def _choose_reuse_input(
    video_path: str,
    output_dir: str,
    src_lang_code: str,
) -> tuple[str, Path | None]:
    video_name = Path(video_path).stem
    output = Path(output_dir)
    source_srt = output / f"{video_name}_{src_lang_code}.srt"
    audio = output / f"{video_name}_audio.wav"

    options = []
    if source_srt.exists():
        options.append(("source_srt", source_srt, "复用原文 SRT，跳过音频提取和语音识别"))
    if audio.exists():
        options.append(("audio", audio, "复用已有音频，跳过音频提取"))

    if not options:
        return "none", None

    print()
    print("  ? 检测到可复用的中间文件:")
    for index, (_, path, desc) in enumerate(options, 1):
        print(f"    {index}. {desc}")
        print(f"       {path}")
    rerun_index = len(options) + 1
    print(f"    {rerun_index}. 重新从视频开始处理")
    print()

    while True:
        choice = input(f"  输入数字 (1-{rerun_index}) [1]: ").strip()
        if not choice:
            return options[0][0], options[0][1]
        if choice.isdigit():
            index = int(choice)
            if 1 <= index <= len(options):
                return options[index - 1][0], options[index - 1][1]
            if index == rerun_index:
                return "none", None
        print(f"  [!] 请输入 1-{rerun_index}")


def _reuse_label(reuse_kind: str, reuse_path: Path | None) -> str:
    if reuse_kind == "source_srt":
        return f"复用原文 SRT: {Path(reuse_path).name}"
    if reuse_kind == "audio":
        return f"复用音频: {Path(reuse_path).name}"
    return "重新处理"


def _same_path(left: str | Path | None, right: str | Path) -> bool:
    if left is None:
        return False
    return Path(left).resolve() == Path(right).resolve()


def _confirm(video_path: str, src_lang: str, tgt_lang: str,
             model: str, device: str, mode: str, output_dir: str,
             burn_content: str, source_color: str, target_color: str,
             reuse_kind: str = "none", reuse_path: Path | None = None) -> bool:
    mode_label = {"srt_only": "仅 SRT 字幕文件", "hard_only": "烧录硬字幕", "both": "SRT + 硬字幕"}[mode]
    print()
    print("  ┌" + "─" * 45 + "┐")
    print(f"  │ 视频: {Path(video_path).name[:39]}")
    print(f"  │ 语言: {src_lang} → {tgt_lang}")
    print(f"  │ 识别模型: {model}")
    print(f"  │ 推理设备: {device}")
    print(f"  │ 处理来源: {_reuse_label(reuse_kind, reuse_path)[:35]}")
    print(f"  │ 字幕方式: {mode_label}")
    if mode in ("hard_only", "both"):
        print(f"  │ 烧录内容: {BURN_CONTENT_LABELS[burn_content]}")
        if burn_content in ("source", "bilingual"):
            print(f"  │ 原文颜色: {SUBTITLE_COLOR_LABELS[source_color]}")
        if burn_content in ("target", "bilingual"):
            print(f"  │ 译文颜色: {SUBTITLE_COLOR_LABELS[target_color]}")
    print(f"  │ 输出目录: {output_dir}")
    print("  └" + "─" * 45 + "┘")
    print()

    return _prompt_yn("确认开始生成字幕?", default=True)


def run():
    _print_header()

    # Step 1: Pick video
    video_path = _pick_video()

    # Step 2: Show video info
    _show_video_info(video_path)

    # Step 3: Setup API key
    api_key = _setup_api_key()

    # Step 4: Choose model
    model_size = _choose_model()

    # Step 5: Choose device
    device = _choose_device()

    # Step 6: Language
    src_lang, tgt_lang = _choose_language()
    src_lang_code = _map_lang_code(src_lang)
    tgt_lang_code = _map_lang_code(tgt_lang)

    # Step 7: Subtitle mode
    mode = _choose_subtitle_mode()
    burn_content, source_color, target_color = _choose_burn_settings(mode)

    # Step 8: Output directory
    output_dir = _prompt("输出目录", "./output")
    reuse_kind, reuse_path = _choose_reuse_input(video_path, output_dir, src_lang_code)

    # Step 9: Confirm
    if not _confirm(
        video_path,
        src_lang,
        tgt_lang,
        model_size,
        device,
        mode,
        output_dir,
        burn_content,
        source_color,
        target_color,
        reuse_kind,
        reuse_path,
    ):
        print("\n  (bye) 已取消\n")
        return

    # Step 10: Execute pipeline
    _run_pipeline(
        video_path,
        api_key,
        model_size,
        src_lang_code,
        tgt_lang_code,
        device,
        mode,
        output_dir,
        burn_content,
        source_color,
        target_color,
        reuse_kind,
        reuse_path,
    )


def _run_pipeline(video_path: str, api_key: str, model_size: str,
                  src_lang_code: str, tgt_lang_code: str, device: str,
                  mode: str, output_dir: str, burn_content: str,
                  source_color: str, target_color: str,
                  reuse_kind: str = "none", reuse_path: Path | None = None):
    video_name = Path(video_path).stem
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    srt_path = f"{output_dir}/{video_name}.srt"
    src_srt_path = f"{output_dir}/{video_name}_{src_lang_code}.srt"

    if reuse_kind == "source_srt":
        print(f"\n  [1/4] 正在读取已有原文 SRT...")
        try:
            segments = parse_srt(str(reuse_path))
        except Exception as e:
            print(f"\n  [X] 原文 SRT 读取失败: {e}\n")
            return
        if not segments:
            print(f"\n  [X] 原文 SRT 没有可翻译的字幕段: {reuse_path}\n")
            return
        print(f"  [OK] 已读取 {len(segments)} 段，跳过音频提取和语音识别")
        if not _same_path(reuse_path, src_srt_path):
            try:
                write_srt(segments, src_srt_path, use_zh=False)
                print(f"  [OK] 原文 SRT 字幕: {src_srt_path}")
            except Exception as e:
                print(f"\n  [X] 原文字幕写入失败: {e}\n")
                return
    else:
        if reuse_kind == "audio":
            audio_path = Path(reuse_path)
            print(f"\n  [1/4] 使用已有音频: {audio_path}")
        else:
            print("\n  [1/4] 正在提取音频...")
            try:
                audio_path = extract_audio(video_path, output_dir)
                print(f"  [OK] 音频已提取")
            except RuntimeError as e:
                print(f"\n  [X] {e}\n")
                return

        # 2. Transcribe
        print(f"\n  [2/4] 正在语音识别 (模型: {model_size})...")
        print("         首次使用会下载模型，请稍候...")
        print(f"  [*] 原文字幕实时保存: {src_srt_path}")
        try:
            with PipelineProgress() as progress:
                with RealtimeSrtWriter(src_srt_path, use_zh=False) as realtime_srt:
                    segments = transcribe(
                        str(audio_path),
                        model_size=model_size,
                        language=src_lang_code,
                        progress_callback=progress,
                        segment_callback=realtime_srt.write,
                        device=device,
                    )
            print(f"  [OK] 识别完成，共 {len(segments)} 段字幕")
        except Exception as e:
            print(f"\n  [X] 语音识别失败: {e}\n")
            print(f"  [i] 已识别的原文字幕已保留: {src_srt_path}\n")
            return

        try:
            write_srt(segments, src_srt_path, use_zh=False)
            print(f"  [OK] 原文 SRT 字幕: {src_srt_path}")
        except Exception as e:
            print(f"\n  [X] 原文字幕写入失败: {e}\n")
            return

    # 3. Translate
    print(f"\n  [3/4] 正在翻译...")
    try:
        with PipelineProgress() as progress:
            segments = translate(
                segments,
                api_key=api_key,
                source_language=src_lang_code,
                target_language=tgt_lang_code,
                progress_callback=progress,
            )
        translated = sum(1 for s in segments if s.text_zh)
        print(f"  [OK] 翻译完成，{translated}/{len(segments)} 段")
    except Exception as e:
        print(f"\n  [X] 翻译失败: {e}\n")
        print(f"  [i] 原文 SRT 已保留: {src_srt_path}\n")
        return

    # 4. Write SRT + Embed
    print(f"\n  [4/4] 正在生成字幕文件...")

    try:
        write_srt(segments, srt_path, use_zh=True)
        print(f"  [OK] 中文字幕: {srt_path}")
    except Exception as e:
        print(f"\n  [X] 字幕写入失败: {e}\n")
        return

    if mode in ("hard_only", "both"):
        print(f"  [4/4] 正在烧录硬字幕到视频...")
        try:
            suffix = burn_output_suffix(burn_content, src_lang_code, tgt_lang_code)
            burn_subtitle_path = write_burn_subtitles(
                segments,
                f"{output_dir}/{video_name}_{suffix}_burn",
                content=burn_content,
                source_color=source_color,
                target_color=target_color,
                video_size=get_video_size(video_path),
            )
            hard_path = f"{output_dir}/{video_name}_{suffix}.mp4"
            print(f"  [OK] 烧录用字幕: {burn_subtitle_path}")
            embed_hard(video_path, burn_subtitle_path, hard_path)
            print(f"  [OK] 硬字幕视频: {hard_path}")
        except Exception as e:
            print(f"\n  [X] 字幕烧录失败: {e}")

    print()
    print("  ═══════════════════════════════════════")
    print("    [OK] 字幕生成完成！")
    print(f"    原文字幕:    {src_srt_path}")
    print(f"    中文字幕:    {srt_path}")
    if mode in ("hard_only", "both"):
        suffix = burn_output_suffix(burn_content, src_lang_code, tgt_lang_code)
        print(f"    硬字幕视频:  {output_dir}/{video_name}_{suffix}.mp4")
    print("  ═══════════════════════════════════════")
    print()
