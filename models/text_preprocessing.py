"""Shared PII redaction and model-text preparation."""

import re
from urllib.parse import parse_qsl, urlsplit


URL_PATTERN = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
SENSITIVE_QUERY_PARAMS = {"token", "email", "id"}
CUSTOM_SENSITIVE_URL_PATTERNS: list[re.Pattern[str]] = []

PII_PATTERNS = [
    (
        re.compile(
            r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?!\w)",
            re.I,
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?<!\w)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])-\d{2}-\d{4}(?!\w)"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(r"(?<!\d)\d{4}([- ])\d{4}\1\d{4}\1\d{4}(?!\d)"),
        "[REDACTED]",
    ),
    (re.compile(r"(?<!\w)[AHK]\d{8}(?!\w)", re.I), "[REDACTED]"),
    (
        re.compile(
            r"(?<!\w)(?:"
            r"\+?60[\s-]?1\d[\s-]?\d{3,4}[\s-]?\d{4}|"
            r"0?1\d[\s-]?\d{3,4}[\s-]?\d{4}|"
            r"\+\d{1,3}[\s-]?\d{6,14}"
            r")(?!\w)"
        ),
        "[REDACTED]",
    ),
    (re.compile(r"(?<!\w)[ABM]\d{2}[A-Z]{2}\d{4}(?!\w)", re.I), "[REDACTED]"),
    (
        re.compile(
            r"(?P<cue>\bMy name is\b\s*|\bName\s*:\s*|\b(?:Mr|Ms|Dr)\.\s*)"
            r"(?P<name>[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})",
            re.I,
        ),
        None,
    ),
    (re.compile(r"(?<!\w)@[A-Za-z0-9_]+"), "[TAG REDACTED]"),
]


def is_sensitive_url(url: str) -> bool:
    parseable_url = url if re.match(r"(?i)^https?://", url) else f"https://{url}"
    query_params = parse_qsl(urlsplit(parseable_url).query, keep_blank_values=True)
    if any(
        key.casefold() in SENSITIVE_QUERY_PARAMS
        or key.casefold().endswith(("_token", "_email", "_id"))
        for key, _ in query_params
    ):
        return True
    return any(pattern.search(url) for pattern in CUSTOM_SENSITIVE_URL_PATTERNS)


def redact_text(value: object) -> object:
    if not isinstance(value, str):
        return value

    preserved_urls: dict[str, str] = {}

    def preserve_or_redact_url(match: re.Match[str]) -> str:
        url = match.group(0)
        if is_sensitive_url(url):
            return "[URL REDACTED]"
        placeholder = f"__PRESERVED_URL_{len(preserved_urls)}__"
        preserved_urls[placeholder] = url
        return placeholder

    value = URL_PATTERN.sub(preserve_or_redact_url, value)
    for pattern, replacement in PII_PATTERNS:
        if replacement is None:
            value = pattern.sub(
                lambda match: match.group("cue") + "[REDACTED]",
                value,
            )
        else:
            value = pattern.sub(replacement, value)

    for placeholder, url in preserved_urls.items():
        value = value.replace(placeholder, url)
    return value


def clean_text_for_model(value: object) -> object:
    if not isinstance(value, str):
        return value
    value = URL_PATTERN.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip()


def prepare_model_text(value: object) -> object:
    return clean_text_for_model(redact_text(value))
