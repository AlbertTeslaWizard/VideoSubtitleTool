import sys
import time
from .srt import Segment


BATCH_SIZE = 15
MAX_RETRIES = 3

LANGUAGE_LABELS = {
    "ja": "日语",
    "zh": "中文",
    "en": "英语",
    "ko": "韩语",
    "fr": "法语",
    "de": "德语",
    "es": "西班牙语",
}

TRANSLATE_PROMPT_TEMPLATE = """将以下{source_language}字幕逐行翻译成{target_language}。

要求：
- 保持编号和 ||| 分隔符格式不变
- 翻译自然、口语化，符合中文字幕习惯
- 不确定的地方结合上下文推断最合理的含义
- 只输出翻译后的内容，不要额外解释

输入：
"""


def translate(
    segments: list[Segment],
    api_key: str,
    source_language: str = "ja",
    target_language: str = "zh",
    progress_callback=None,
) -> list[Segment]:
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
    )

    # Filter segments that have text
    text_segments = [s for s in segments if s.text]

    if progress_callback:
        progress_callback("translate_start", len(text_segments))

    batches = _make_batches(text_segments)
    translated_count = 0

    source_label = _language_label(source_language)
    target_label = _language_label(target_language)
    for batch in batches:
        prompt = _build_prompt(batch, source_label, target_label)
        result = _call_with_retry(client, prompt, source_label, target_label)

        for s, zh_text in zip(batch, result):
            s.text_zh = zh_text

        translated_count += len(batch)
        if progress_callback:
            progress_callback("translate_progress", translated_count)

    if progress_callback:
        progress_callback("translate_done", translated_count)

    return segments


def _make_batches(segments: list[Segment]) -> list[list[Segment]]:
    batches = []
    for i in range(0, len(segments), BATCH_SIZE):
        batches.append(segments[i:i + BATCH_SIZE])
    return batches


def _language_label(language: str) -> str:
    return LANGUAGE_LABELS.get(language, language)


def _build_prompt(
    batch: list[Segment],
    source_language: str,
    target_language: str,
) -> str:
    lines = []
    for i, seg in enumerate(batch):
        lines.append(f"{i}|||{seg.text}")
    return TRANSLATE_PROMPT_TEMPLATE.format(
        source_language=source_language,
        target_language=target_language,
    ) + "\n".join(lines)


def _call_with_retry(
    client,
    prompt: str,
    source_language: str,
    target_language: str,
) -> list[str]:
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"你是一个专业的{source_language}→{target_language}"
                            "字幕翻译器。严格按格式输出，不添加任何多余内容。"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=4096,
            )
            content = resp.choices[0].message.content
            return _parse_response(content)
        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                wait = (attempt + 1) * 2
                time.sleep(wait)

    raise RuntimeError(f"翻译 API 调用失败，已重试 {MAX_RETRIES} 次: {last_error}")


def _parse_response(content: str) -> list[str]:
    results = []
    for line in content.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        if "|||" in line:
            parts = line.split("|||", 1)
            if len(parts) == 2 and parts[0].strip().isdigit():
                results.append(parts[1].strip())
                continue
        # If the line doesn't match the expected format,
        # add it as-is if we haven't filled all slots
        if len(results) < BATCH_SIZE:
            results.append(line)
    return results
