#!/usr/bin/env python3
"""Pre-commit secret gate.

Two questions, both answered on the STAGED diff only (so it stays fast and so
it asks "does what I am about to commit carry a secret", not "was something
leaked years ago"):

  1. Does any added line contain a HIGH-CONFIDENCE provider credential?
     Those prefixes are long and distinctive: a false positive is essentially
     impossible, so they always block.

  2. Does .env.example carry a REAL-LOOKING value? That file is tracked and
     reads like a place to paste keys, so it is the one file that can drift
     from placeholder into leak. Env files proper are gitignored; .example is
     the exception.

Deliberately NOT flagged, because they are benign and would make the gate
cry wolf until someone disables it:
  - <...>, ${VAR}, your_..., changeme, example, xxx, REDACTED, sk-...
  - URLs (http://, https://) and absolute paths
  - values that are purely numeric
  - anything whose key name does not look credential-ish (MAX_TOKENS=4096,
    TERMINAL_MODAL_IMAGE=nikolaik/python-nodejs:python3.11-nodejs20)

Prints file + key name + category only. Never prints a value.
"""

from __future__ import annotations

import re
import subprocess
import sys

# Distinctive provider prefixes. Length floors keep short test fixtures out.
HIGH_CONFIDENCE = [
    ("openai",         re.compile(r"\bsk-(?:proj-|svcacct-|admin-|eph-)?[A-Za-z0-9_\-]{32,}")),
    ("anthropic",      re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{24,}")),
    ("github_pat",     re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}")),
    ("github_fine",    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("aws_akid",       re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack",          re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{20,}")),
    ("huggingface",    re.compile(r"\bhf_[A-Za-z0-9]{34,}")),
    ("google_api",     re.compile(r"\bAIza[0-9A-Za-z_\-]{35}")),
    ("xai",            re.compile(r"\bxai-[A-Za-z0-9]{40,}")),
    ("groq",           re.compile(r"\bgsk_[A-Za-z0-9]{40,}")),
    ("tavily",         re.compile(r"\btvly-[A-Za-z0-9]{20,}")),
    ("fireworks",      re.compile(r"\bfw_[A-Za-z0-9]{30,}")),
    ("openrouter",     re.compile(r"\br8_[A-Za-z0-9]{30,}")),
    ("stripe_live",    re.compile(r"\bsk_live_[A-Za-z0-9]{20,}")),
    ("private_key",    re.compile(r"-----BEGIN (?:RSA|OPENSSH|EC|DSA|PGP) PRIVATE KEY-----")),
]

PLACEHOLDER = re.compile(
    r"^(?:"
    r"|.*\$\{.*\}"          # ${VAR}
    r"|.*<[^>]*>.*"         # <your-key>
    r"|.*\.\.\..*"          # sk-...
    r"|.*REDACTED.*"
    r"|(?i:.*(?:your|example|placeholder|changeme|change_me|dummy|fake|sample|test|xxx|todo|none|null|unset|tbd).*)"
    r")$"
)

CREDENTIAL_KEY = re.compile(
    r"(?i)(?:^|_)(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|CRED|CREDS|"
    r"CREDENTIAL|CREDENTIALS|AUTH|DSN|PRIVATE|BEARER|SESSION)(?:$|_)"
)

ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def staged_diff() -> str:
    return subprocess.run(
        ["git", "diff", "--cached", "-U0", "--no-color"],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout


def added_lines(diff: str):
    """Yield (path, lineno, text) for added lines, tracking the target file."""
    path = None
    nxt = None
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            path = raw[6:]
        elif raw.startswith("+++ /dev/null"):
            path = None
        elif raw.startswith("@@"):
            m = re.search(r"\+(\d+)", raw)
            nxt = int(m.group(1)) if m else None
        elif raw.startswith("+") and not raw.startswith("+++"):
            if path and nxt is not None:
                yield path, nxt, raw[1:]
                nxt += 1


def is_benign_value(value: str) -> bool:
    v = value.strip().strip('"').strip("'")
    if not v:
        return True
    if PLACEHOLDER.match(v):
        return True
    if v.startswith(("http://", "https://", "/", "~/")):
        return True
    if re.fullmatch(r"\d+", v):
        return True
    if v in {"true", "false", "none", "null", "0", "1"}:
        return True
    return False


def main() -> int:
    try:
        diff = staged_diff()
    except subprocess.CalledProcessError:
        return 0  # not a git context: do not block unrelated work

    findings: list[tuple[str, int, str]] = []

    for path, lineno, text in added_lines(diff):
        # 1. high-confidence provider credential anywhere
        for name, pat in HIGH_CONFIDENCE:
            if pat.search(text):
                findings.append((path, lineno, f"{name} credential"))
                break

        # 2. .env.example specifically: a real-looking value for a credential key
        base = path.rsplit("/", 1)[-1]
        if base in (".env.example", ".env.sample", ".env.template"):
            m = ENV_LINE.match(text)
            if not m:
                continue
            key, value = m.group(1), m.group(2)
            if not CREDENTIAL_KEY.search(key):
                continue
            if is_benign_value(value):
                continue
            v = value.strip().strip('"').strip("'")
            # a credential-ish key carrying a long opaque value is a real key
            if len(v) >= 16 and re.search(r"[A-Za-z]", v):
                findings.append((path, lineno, f"real-looking value for {key}"))

    if findings:
        print("SECRET GATE: blocked - staged changes contain credentials", file=sys.stderr)
        for path, lineno, why in findings:
            print(f"  {path}:{lineno}  {why}", file=sys.stderr)
        print(
            "\nReplace the value with a placeholder (<your-key>, ${VAR}) and "
            "keep the real value in ~/.hermes/.env (gitignored).\n"
            "Values are never printed by this gate.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
