"""Debug script to inspect Gemini model access for the current API key."""

from __future__ import annotations

import os

import google.genai as genai
from dotenv import load_dotenv


def main() -> None:
    """Load API key, list models, and print generateContent support."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        print("GEMINI_API_KEY is missing in .env")
        return

    # Requested path: try configure/list_models first.
    models = None
    if hasattr(genai, "configure") and hasattr(genai, "list_models"):
        try:
            genai.configure(api_key=api_key)
            models = genai.list_models()
        except Exception as exc:
            print(f"configure/list_models failed: {exc}")

    # Fallback for current google.genai client API.
    if models is None:
        try:
            client = genai.Client(api_key=api_key)
            models = client.models.list()
        except Exception as exc:
            print(f"Failed to list models: {exc}")
            return

    print("Available models:")
    found_any = False
    for model in models:
        found_any = True
        name = getattr(model, "name", "<unknown>")
        methods = getattr(model, "supported_generation_methods", None)
        supports_generate_content = False
        if isinstance(methods, list):
            supports_generate_content = any(
                str(method).lower() == "generatecontent" for method in methods
            )
        print(f"- {name} | supports generateContent: {supports_generate_content}")

    if not found_any:
        print("(No models returned)")


if __name__ == "__main__":
    main()
