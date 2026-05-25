#!/usr/bin/env python3
"""
patch_models.py — 为 SciCode 的 models.py 注入 Ollama 支持

在 SciCode-main/ 目录下运行：
  python patch_models.py

该脚本会：
1. 备份 src/scicode/gen/models.py → models.py.bak
2. 追加 generate_ollama_response 函数
3. 修改 get_model_function 以支持 "ollama/..." 前缀
"""

from pathlib import Path
import shutil

MODELS_PATH = Path("src/scicode/gen/models.py")

OLLAMA_CODE = '''

# ========== Ollama 本地推理适配 (自动注入) ==========
import requests as _ollama_requests


def generate_ollama_response(prompt: str, *, model: str = "qwen3:32b",
                              temperature: float = 0.0,
                              system_prompt: str = "",
                              timeout: int = 300,
                              **kwargs) -> str:
    """调用本地 Ollama OpenAI-compatible endpoint"""
    url = "http://localhost:11434/v1/chat/completions"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    resp = _ollama_requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]
'''

OLD_ELSE = '    else:\n        raise ValueError(f"Model {model} not supported")'
NEW_ELSE = (
    '    elif model.startswith("ollama/"):\n'
    '        actual_model = model.removeprefix("ollama/")\n'
    '        return partial(generate_ollama_response, model=actual_model, **kwargs)\n'
    '    else:\n'
    '        raise ValueError(f"Model {model} not supported")'
)


def main():
    if not MODELS_PATH.exists():
        print(f"ERROR: {MODELS_PATH} not found.")
        print("Make sure you run this script from the SciCode-main/ directory.")
        return

    # Backup
    backup = Path(str(MODELS_PATH) + ".bak")
    shutil.copy2(MODELS_PATH, backup)
    print(f"Backup: {backup}")

    content = MODELS_PATH.read_text(encoding="utf-8")

    # Check if already patched
    if "generate_ollama_response" in content:
        print("Already patched — skipping.")
        return

    # Append Ollama function
    content += OLLAMA_CODE

    # Patch get_model_function
    if OLD_ELSE in content:
        content = content.replace(OLD_ELSE, NEW_ELSE)
        print("Patched get_model_function to support ollama/ prefix.")
    else:
        print("[WARN] Could not find the exact else-clause to patch.")
        print("  Please manually add the ollama branch to get_model_function().")

    MODELS_PATH.write_text(content, encoding="utf-8")
    print(f"Patched: {MODELS_PATH}")
    print("\nTest with:")
    print("  python -c \"from scicode.gen.models import generate_ollama_response; "
          "print(generate_ollama_response('Say OK', model='qwen3:8b'))\"")


if __name__ == "__main__":
    main()
