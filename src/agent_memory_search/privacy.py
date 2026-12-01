"""Apply line-preserving filters before indexing or encoding text."""

import re
from hashlib import sha256

MARKER = "[REDACTED]"
BUILTINS = (
    r"(?is)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
    r"""(?im)(?<![\w"'=-])["']?(?:[a-z0-9]+[_-])*(?:password|passwd|passphrase|token|secret|api[_ -]?key|private[_ -]?key|authorization)["']?[ \t]*(?:=|:)[ \t]*(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\r\n]*(?:\n[ \t]+[^\r\n]+)*)""",
    r"(?i)\b(?:bearer|basic)[ \t]+[a-z0-9_+./=-]{8,}",
    r"(?i)\b(?:gh[pousr]_|github_pat_|sk-(?:proj-)?|xox[baprs]-|AIza|AKIA|ASIA)[a-z0-9_-]{16,}",
    r"\beyJ[\w-]+\.[\w-]+\.[\w-]+\b",
    r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,63}\b",
    r"(?<![\w\d-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})[ .-]?\d{3,4}[ .-]?\d{4}(?![\w\d-])",
    r"(?i)\b[a-z][a-z0-9+.-]*://[^\s<>/]+:[^\s<>/]+@[^\s<>]+",
)
INJECTED = re.compile(
    r"(?im)^[ \t]*(?:<\s*(?:environment_context|session_context|hook_context|system-reminder|"
    r"developer_instructions|user_instructions|local-command-caveat)\b|#\s*AGENTS\.md instructions\b)"
)


class Redactor:
    def __init__(self, extra=()):
        self.patterns = [re.compile(pattern) for pattern in BUILTINS]
        for number, pattern in enumerate(extra, 1):
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid redaction pattern {number}") from exc
            if compiled.search("") is not None:
                raise ValueError(f"Redaction pattern {number} matches empty text")
            self.patterns.append(compiled)
        rules = "\0".join([INJECTED.pattern, *(pattern.pattern for pattern in self.patterns)])
        self.identity = sha256(rules.encode("utf-8")).hexdigest()

    def __call__(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        for pattern in self.patterns:
            text = pattern.sub(lambda match: MARKER + "\n" * match[0].count("\n"), text)
        return text
