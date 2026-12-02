import json
import re

import black


def wrap_code(code: str, lang="python") -> str:
    return f"```{lang}\n{code}\n```"


def is_valid_python_script(script):
    try:
        compile(script, "<string>", "exec")
        return True
    except SyntaxError:
        return False


def extract_jsons(text):
    json_objects = []
    matches = re.findall(r"\{.*?\}", text, re.DOTALL)
    for match in matches:
        try:
            json_obj = json.loads(match)
            json_objects.append(json_obj)
        except json.JSONDecodeError:
            pass

    if len(json_objects) == 0 and not text.endswith("}"):
        json_objects = extract_jsons(text + "}")
        if len(json_objects) > 0:
            return json_objects

    return json_objects


def trim_long_string(string, threshold=5100, k=2500):
    """Truncate to first-k + last-k; rescue `Final ... Validation ... : <num>` lines into the middle."""
    if len(string) <= threshold:
        return string

    strict = re.compile(r'^Final\s+Validation\s+\w+\s*[:=]\s*[-+]?\d', re.IGNORECASE | re.MULTILINE)
    key_lines = [l for l in string.split('\n') if strict.search(l)]
    if not key_lines:
        loose = re.compile(r'Final\s+[\w\s]*?Validation\s+[\w\s]*?[:=]\s*[-+]?\d', re.IGNORECASE)
        key_lines = [l for l in string.split('\n') if loose.search(l)]

    first_k_chars = string[:k]
    last_k_chars = string[-k:]
    truncated_len = len(string) - 2 * k

    if key_lines:
        key_block = '\n'.join(key_lines[-3:])
        return (
            f"{first_k_chars}\n"
            f" ... [{truncated_len} characters truncated] ... \n"
            f"{key_block}\n"
            f" ... [output continues] ... \n"
            f"{last_k_chars}"
        )
    return f"{first_k_chars}\n ... [{truncated_len} characters truncated] ... \n{last_k_chars}"


_FENCE_LINE = re.compile(r"^\s*```[A-Za-z0-9_+-]*\s*$", re.MULTILINE)


def strip_code_fences(code: str) -> str:
    """Remove Markdown fence lines that survived extraction.

    A model answer usually wraps code in ```python ... ```. The paired regex in
    extract_code requires both fences; when the answer is truncated and the
    closing fence is gone, the fallback path keeps the opening fence as content
    and the script starts with '```python' — a SyntaxError on line 1 that
    discards the whole candidate (observed: 2 of 4 candidates in one run).

    Stripping every line that consists only of a fence marker is safe for real
    Python: a bare ``` line is never valid code, while triple-quoted strings
    always carry content or are indented inside a statement.
    """
    if "```" not in code:
        return code
    cleaned = _FENCE_LINE.sub("", code)
    # An opening fence may share its line with the first statement.
    cleaned = re.sub(r"^\s*```(?:python|py)?\s*", "", cleaned, count=1)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    return cleaned


def extract_code(text):
    parsed_codes = []

    matches = re.findall(r"```(python)?\n*(.*?)\n*```", text, re.DOTALL)
    for match in matches:
        code_block = match[1]
        parsed_codes.append(code_block)

    if len(parsed_codes) == 0:
        matches = re.findall(r"^(```(python)?)?\n?(.*?)\n?(```)?$", text, re.DOTALL)
        if matches:
            code_block = matches[0][2]
            parsed_codes.append(code_block)

    valid_code_blocks = [
        format_code(c) for c in parsed_codes if is_valid_python_script(c)
    ]
    merged = format_code("\n\n".join(valid_code_blocks))
    # Fences can survive the fallback path above; strip them so the merged
    # script is at least syntactically loadable.
    merged = strip_code_fences(merged)
    return format_code(merged) if merged else merged


def extract_text_up_to_code(s):
    if "```" not in s:
        return ""
    return s[: s.find("```")].strip()


def extract_plan_from_diff_response(text: str) -> str:
    if not text:
        return ""

    stop_tokens = [
        "<<<<<<< SEARCH",
        "< SEARCH",
        ">>>>>>> REPLACE",
        "=======",
        "```",
    ]

    def cut_at_stop(s: str) -> str:
        indices = [s.find(token) for token in stop_tokens if s.find(token) != -1]
        if indices:
            return s[: min(indices)]
        return s

    if "Fixed Code Plan:" in text:
        candidate = text.split("Fixed Code Plan:", 1)[1]
        return cut_at_stop(candidate).strip()

    if "Plan:" in text:
        candidate = text.split("Plan:", 1)[1]
        return cut_at_stop(candidate).strip()

    return cut_at_stop(text).strip()


def extract_review(text):
    parsed_codes = []

    matches = re.findall(r"```(json)?\n*(.*?)\n*```", text, re.DOTALL)
    for match in matches:
        code_block = match[1]
        parsed_codes.append(code_block)

    if len(parsed_codes) == 0:
        matches = re.findall(r"^(```(json)?)?\n?(.*?)\n?(```)?$", text, re.DOTALL)
        if matches:
            code_block = matches[0][2]
            parsed_codes.append(code_block)

    if len(parsed_codes) == 0 or not parsed_codes[0].strip():
        json_objects = extract_jsons(text)
        if len(json_objects) > 0:
            return json_objects[0]
        raise ValueError(f"No JSON found in text")

    try:
        review = json.loads(parsed_codes[0].strip())
        return review
    except json.JSONDecodeError:
        json_objects = extract_jsons(text)
        if len(json_objects) > 0:
            return json_objects[0]
        raise


def format_code(code) -> str:
    try:
        return black.format_str(code, mode=black.FileMode())
    except black.parsing.InvalidInput:  # type: ignore
        return code
