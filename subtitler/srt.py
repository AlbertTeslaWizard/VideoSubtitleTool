import re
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
    "default": "&H00FFFFFF",
    "white": "&H00FFFFFF",
    "yellow": "&H0000FFFF",
    "cyan": "&H00FFFF00",
    "green": "&H0000FF00",
    "blue": "&H00FF0000",
    "red": "&H000000FF",
    "gray": "&H00808080",
}


@dataclass
class Segment:
    start: float
    end: float
    text: str
    text_zh: str = ""


def _fmt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: list[Segment], path: str, use_zh: bool = True):
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            text = seg.text_zh if use_zh else seg.text
            if not text:
                continue
            f.write(f"{i}\n")
            f.write(f"{_fmt_ts(seg.start)} --> {_fmt_ts(seg.end)}\n")
            f.write(f"{text}\n\n")


def write_burn_subtitles(
    segments: list[Segment],
    path_base: str,
    content: str = "target",
    source_color: str = "default",
    target_color: str = "default",
) -> str:
    """Write the subtitle file used for hard-burning and return its path."""
    _validate_burn_options(content, source_color, target_color)

    use_ass = _needs_ass(content, source_color, target_color)
    path = f"{path_base}.ass" if use_ass else f"{path_base}.srt"
    if use_ass:
        _write_burn_ass(segments, path, content, source_color, target_color)
    else:
        _write_burn_srt(segments, path, content)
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
        content = f.read()

    pattern = re.compile(
        r"(\d+)\n"
        r"(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n"
        r"((?:.+\n?)+?)(?=\n\d+\n|\Z)"
    )
    segments = []
    for m in pattern.finditer(content):
        start = _parse_ts(m.group(2))
        end = _parse_ts(m.group(3))
        text = m.group(4).strip()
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


def _needs_ass(content: str, source_color: str, target_color: str) -> bool:
    if content in ("source", "bilingual") and source_color != "default":
        return True
    if content in ("target", "bilingual") and target_color != "default":
        return True
    return False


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
):
    with open(path, "w", encoding="utf-8") as f:
        f.write("[Script Info]\n")
        f.write("ScriptType: v4.00+\n")
        f.write("WrapStyle: 2\n")
        f.write("ScaledBorderAndShadow: yes\n")
        f.write("YCbCr Matrix: TV.709\n\n")
        f.write("[V4+ Styles]\n")
        f.write(
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        )
        f.write(_ass_style("Source", ASS_COLORS[source_color]))
        f.write(_ass_style("Target", ASS_COLORS[target_color]))
        f.write("\n[Events]\n")
        f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

        for seg in segments:
            lines = _burn_lines(seg, content)
            if not lines:
                continue
            first_style = _ass_style_name(lines[0][0])
            text = _ass_dialogue_text(lines)
            f.write(
                f"Dialogue: 0,{_fmt_ass_ts(seg.start)},{_fmt_ass_ts(seg.end)},"
                f"{first_style},,0,0,0,,{text}\n"
            )


def _ass_style(name: str, primary_color: str) -> str:
    return (
        f"Style: {name},Microsoft YaHei,24,{primary_color},&H000000FF,"
        "&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,30,30,36,1\n"
    )


def _burn_lines(seg: Segment, content: str) -> list[tuple[str, str]]:
    lines = []
    source_text = _clean_subtitle_text(seg.text)
    target_text = _clean_subtitle_text(seg.text_zh)

    if content in ("source", "bilingual") and source_text:
        lines.append(("source", source_text))
    if content in ("target", "bilingual") and target_text:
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
