"""Small security helpers shared by the web page and the tests."""
from __future__ import annotations


def redact(text, *secrets) -> str:
    """``text`` with every secret (API key, Authorization header value) replaced by ***."""
    out = str(text)
    for secret in secrets:
        if secret and len(str(secret)) >= 4:
            out = out.replace(str(secret), "***")
    return out
