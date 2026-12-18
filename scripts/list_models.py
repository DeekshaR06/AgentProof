"""List the Gemini models your API key can use, so you can pick a real model name.

Run:   python -m scripts.list_models
Then, if the default in core/llm.py is not in the list, set GEMINI_MODEL to one that is.
Free-tier limits change: check them for your model at https://aistudio.google.com
(the rate limit view), not from memory.
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        print("Set the GEMINI_API_KEY environment variable first (README step 2).")
        return 1
    from google import genai

    from core.llm import DEFAULT_MODEL

    client = genai.Client(api_key=key)
    current = os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    print(f"model AgentProof will use: {current}\n")
    found = False
    for model in client.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if actions and "generateContent" not in actions:
            continue
        name = str(getattr(model, "name", "")).replace("models/", "")
        marker = "   <- current" if name == current else ""
        print(f"  {name}{marker}")
        found = True
    if not found:
        print("No models were listed. Check that the key is valid.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
