import re
import unicodedata
from dataclasses import dataclass

BURN_SUBTITLE_CHOICES = ("source", "target", "bilingual")
SUBTITLE_COLOR_CHOICES = (
    "default",
    "white",
    "yellow",
    "cyan",
    "green",
    "blue",
    "red",
    "gray",
)
SUBTITLE_COLOR_LABELS = {
    "default": "默认",
    "white": "白色",
    "yellow": "黄色",
    "cyan": "青色",
    "green": "绿色",
    "blue": "蓝色",
    "red": "红色",
    "gray": "灰色",
}

# ASS stores colors as &HAABBGGRR.
ASS_COLORS = {
    "default": "&H0000D7FF",
    "white": "&H00FFFFFF",
    "yellow": "&H0000FFFF",
    "cyan": "&H00FFFF00",
    "green": "&H0000FF00",
    "blue": "&H00FF0000",
    "red": "&H000000FF",
    "gray": "&H00808080",
}

DEFAULT_VIDEO_SIZE = (1920, 1080)
REFERENCE_HEIGHT = 1080
TARGET_FONT_SIZE_REF = 56
SOURCE_FONT_SIZE_REF = 40
TARGET_OUTLINE_REF = 5
SOURCE_OUTLINE_REF = 4
SUBTITLE_MARGIN_X_RATIO = 0.08
SUBTITLE_MARGIN_V_RATIO = 0.10


@dataclass
class Segment:
    start: float
    end: float
    text: str
    text_zh: str = ""


@dataclass(frozen=True)
class _AssLayout:
    width: int
    height: int
    margin_l: int
    margin_r: int
    margin_v: int
    target_font_size: int
    source_font_size: int
    target_outline: int
    source_outline: int
    shadow: int


def _fmt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt_entry(file_obj, index: int, seg: Segment, use_zh: bool = True, flush: bool = False) -> bool:
    text = seg.text_zh if use_zh else seg.text
    if not text:
        return False
    file_obj.write(f"{index}\n")
    file_obj.write(f"{_fmt_ts(seg.start)} --> {_fmt_ts(seg.end)}\n")
    file_obj.write(f"{text}\n\n")
    if flush:
        file_obj.flush()
    return True


class RealtimeSrtWriter:
    def __init__(self, path: str, use_zh: bool = False):
        self.path = path
        self.use_zh = use_zh
        self._file = None

    def __enter__(self):
        self._file = open(self.path, "w", encoding="utf-8")
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        if self._file is not None:
            self._file.close()
            self._file = None

    def write(self, seg: Segment, index: int):
        if self._file is None:
            raise RuntimeError("实时 SRT writer 尚未打开")
        write_srt_entry(self._file, index, seg, use_zh=self.use_zh, flush=True)


def write_srt(segments: list[Segment], path: str, use_zh: bool = True):
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            write_srt_entry(f, i, seg, use_zh=use_zh)


def write_burn_subtitles(
    segments: list[Segment],
    path_base: str,
    content: str = "target",
    source_color: str = "default",
    target_color: str = "default",
    video_size: tuple[int, int] | None = None,
) -> str:
    """Write the subtitle file used for hard-burning and return its path."""
    _validate_burn_options(content, source_color, target_color)

    path = f"{path_base}.ass"
    layout = _ass_layout(video_size)
    _write_burn_ass(segments, path, content, source_color, target_color, layout)
    return path


def burn_output_suffix(content: str, src_lang: str, tgt_lang: str = "zh") -> str:
    if content == "source":
        return src_lang
    if content == "target":
        return tgt_lang
    if content == "bilingual":
        return "bilingual"
    raise ValueError(f"不支持的烧录字幕内容: {content}")


def parse_srt(path: str) -> list[Segment]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().replace("\r\n", "\n").replace("\r", "\n")

    segments = []
    for block in re.split(r"\n{2,}", content.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue

        timing_index = 1 if lines[0].isdigit() else 0
        if timing_index >= len(lines):
            continue

        match = re.match(
            r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*"
            r"(\d{2}:\d{2}:\d{2},\d{3})",
            lines[timing_index],
        )
        if not match:
            continue

        start = _parse_ts(match.group(1))
        end = _parse_ts(match.group(2))
        text = "\n".join(lines[timing_index + 1:]).strip()
        segments.append(Segment(start=start, end=end, text=text))
    return segments


def _parse_ts(ts: str) -> float:
    h, m, s_ms = ts.split(":")
    s, ms = s_ms.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _validate_burn_options(content: str, source_color: str, target_color: str):
    if content not in BURN_SUBTITLE_CHOICES:
        raise ValueError(f"不支持的烧录字幕内容: {content}")
    if source_color not in SUBTITLE_COLOR_CHOICES:
        raise ValueError(f"不支持的原文字幕颜色: {source_color}")
    if target_color not in SUBTITLE_COLOR_CHOICES:
        raise ValueError(f"不支持的译文字幕颜色: {target_color}")


def _write_burn_srt(segments: list[Segment], path: str, content: str):
    with open(path, "w", encoding="utf-8") as f:
        index = 1
        for seg in segments:
            lines = [text for _, text in _burn_lines(seg, content)]
            if not lines:
                continue
            f.write(f"{index}\n")
            f.write(f"{_fmt_ts(seg.start)} --> {_fmt_ts(seg.end)}\n")
            f.write("\n".join(lines))
            f.write("\n\n")
            index += 1


def _write_burn_ass(
    segments: list[Segment],
    path: str,
    content: str,
    source_color: str,
    target_color: str,
    layout: _AssLayout,
):
    with open(path, "w", encoding="utf-8") as f:
        f.write("[Script Info]\n")
        f.write("ScriptType: v4.00+\n")
        f.write(f"PlayResX: {layout.width}\n")
        f.write(f"PlayResY: {layout.height}\n")
        f.write("WrapStyle: 0\n")
        f.write("ScaledBorderAndShadow: yes\n")
        f.write("YCbCr Matrix: TV.709\n\n")
        f.write("[V4+ Styles]\n")
        f.write(
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        )
        f.write(
            _ass_style(
                "Source",
                ASS_COLORS[source_color],
                layout.source_font_size,
                layout.source_outline,
                layout.shadow,
                layout,
            )
        )
        f.write(
            _ass_style(
                "Target",
                ASS_COLORS[target_color],
                layout.target_font_size,
                layout.target_outline,
                layout.shadow,
                layout,
            )
        )
        f.write("\n[Events]\n")
        f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

        for seg in segments:
            lines = _wrapped_burn_lines(seg, content, layout)
            if not lines:
                continue
            first_style = _ass_style_name(lines[0][0])
            text = _ass_dialogue_text(lines)
            f.write(
                f"Dialogue: 0,{_fmt_ass_ts(seg.start)},{_fmt_ass_ts(seg.end)},"
                f"{first_style},,0,0,0,,{text}\n"
            )


def _ass_style(
    name: str,
    primary_color: str,
    font_size: int,
    outline: int,
    shadow: int,
    layout: _AssLayout,
) -> str:
    return (
        f"Style: {name},Microsoft YaHei,{font_size},{primary_color},&H000000FF,"
        f"&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{outline},"
        f"{shadow},2,{layout.margin_l},{layout.margin_r},{layout.margin_v},1\n"
    )


def _burn_lines(seg: Segment, content: str) -> list[tuple[str, str]]:
    lines = []
    source_text = _clean_subtitle_text(seg.text)
    target_text = _clean_subtitle_text(seg.text_zh)

    if content == "bilingual":
        if target_text:
            lines.append(("target", target_text))
        if source_text:
            lines.append(("source", source_text))
        return lines

    if content == "source" and source_text:
        lines.append(("source", source_text))
    if content == "target" and target_text:
        lines.append(("target", target_text))
    return lines


def _clean_subtitle_text(text: str) -> str:
    return "\n".join(line.strip() for line in text.strip().splitlines() if line.strip())


def _fmt_ass_ts(seconds: float) -> str:
    centiseconds = round(seconds * 100)
    h = centiseconds // 360000
    centiseconds %= 360000
    m = centiseconds // 6000
    centiseconds %= 6000
    s = centiseconds // 100
    cs = centiseconds % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_dialogue_text(lines: list[tuple[str, str]]) -> str:
    parts = []
    for index, (role, text) in enumerate(lines):
        if index:
            parts.append(r"\N")
        if index and role != lines[index - 1][0]:
            parts.append(r"{\r" + _ass_style_name(role) + "}")
        parts.append(_escape_ass_text(text))
    return "".join(parts)


def _ass_style_name(role: str) -> str:
    return "Source" if role == "source" else "Target"


def _escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", r"\N")
    )


def _ass_layout(video_size: tuple[int, int] | None) -> _AssLayout:
    width, height = _normalize_video_size(video_size)
    return _AssLayout(
        width=width,
        height=height,
        margin_l=max(24, round(width * SUBTITLE_MARGIN_X_RATIO)),
        margin_r=max(24, round(width * SUBTITLE_MARGIN_X_RATIO)),
        margin_v=max(36, round(height * SUBTITLE_MARGIN_V_RATIO)),
        target_font_size=_scale_by_height(height, TARGET_FONT_SIZE_REF, 24),
        source_font_size=_scale_by_height(height, SOURCE_FONT_SIZE_REF, 18),
        target_outline=_scale_by_height(height, TARGET_OUTLINE_REF, 2),
        source_outline=_scale_by_height(height, SOURCE_OUTLINE_REF, 2),
        shadow=max(0, _scale_by_height(height, 1, 0)),
    )


def _normalize_video_size(video_size: tuple[int, int] | None) -> tuple[int, int]:
    if video_size:
        try:
            width = int(video_size[0])
            height = int(video_size[1])
        except (TypeError, ValueError, IndexError):
            width, height = DEFAULT_VIDEO_SIZE
        else:
            if width > 0 and height > 0:
                return width, height
    return DEFAULT_VIDEO_SIZE


def _scale_by_height(height: int, reference_value: int, minimum: int) -> int:
    return max(minimum, round(height * reference_value / REFERENCE_HEIGHT))


def _wrapped_burn_lines(
    seg: Segment,
    content: str,
    layout: _AssLayout,
) -> list[tuple[str, str]]:
    max_width = max(1, layout.width - layout.margin_l - layout.margin_r)
    wrapped = []
    for role, text in _burn_lines(seg, content):
        font_size = (
            layout.source_font_size if role == "source" else layout.target_font_size
        )
        max_units = max_width / font_size
        wrapped.extend((role, line) for line in _wrap_text(text, max_units))
    return wrapped


def _wrap_text(text: str, max_units: float) -> list[str]:
    lines = []
    for raw_line in text.splitlines():
        tokens = _wrap_tokens(raw_line.strip())
        line = ""
        for token in tokens:
            if token == " ":
                if line and not line.endswith(" "):
                    line += token
                continue

            candidate = f"{line}{token}" if line else token
            if line and _text_units(candidate) > max_units:
                lines.append(line.rstrip())
                line = ""

            if _text_units(token) > max_units:
                pieces = _split_oversize_token(token, max_units)
                lines.extend(pieces[:-1])
                line = pieces[-1] if pieces else ""
            else:
                line = f"{line}{token}" if line else token

        if line.strip():
            lines.append(line.strip())
    return lines


def _wrap_tokens(text: str) -> list[str]:
    tokens = []
    word = []
    last_was_space = False

    def flush_word():
        if word:
            tokens.append("".join(word))
            word.clear()

    for char in text:
        if char.isspace():
            flush_word()
            if tokens and not last_was_space:
                tokens.append(" ")
            last_was_space = True
            continue

        last_was_space = False
        if _is_word_char(char):
            word.append(char)
        else:
            flush_word()
            tokens.append(char)

    flush_word()
    return tokens


def _is_word_char(char: str) -> bool:
    return char.isascii() and (char.isalnum() or char in "'-_&/")


def _split_oversize_token(token: str, max_units: float) -> list[str]:
    pieces = []
    piece = ""
    for char in token:
        candidate = f"{piece}{char}"
        if piece and _text_units(candidate) > max_units:
            pieces.append(piece)
            piece = char
        else:
            piece = candidate
    if piece:
        pieces.append(piece)
    return pieces


def _text_units(text: str) -> float:
    return sum(_char_units(char) for char in text)


def _char_units(char: str) -> float:
    if char.isspace():
        return 0.35
    if unicodedata.category(char).startswith("M"):
        return 0.0
    if unicodedata.east_asian_width(char) in ("F", "W"):
        return 1.0
    if char in ".,;:!?)]}'\"":
        return 0.35
    if char in "([{/\\|-":
        return 0.45
    return 0.58
