"""OpenAI 兼容的大模型调用封装，默认适配 DeepSeek。"""

import os

import requests

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"


def is_configured(config=None):
    """是否已配置可用的 API Key（会话配置或环境变量）。"""
    key = ((config or {}).get("api_key") or os.getenv("DEEPSEEK_API_KEY", "")).strip()
    return bool(key)


def chat_completion(messages, config=None, temperature=0.3, timeout=90):
    """调用 /chat/completions 接口，返回模型文本；失败时抛出 RuntimeError。"""
    config = config or {}
    api_key = (config.get("api_key") or os.getenv("DEEPSEEK_API_KEY", "")).strip()
    if not api_key:
        raise RuntimeError("未配置 API Key")

    base_url = (config.get("base_url") or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    model = config.get("model") or os.getenv("DEEPSEEK_MODEL") or DEFAULT_MODEL

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"网络请求失败：{exc}") from exc

    if resp.status_code >= 400:
        raise RuntimeError(f"接口返回 {resp.status_code}：{resp.text[:200]}")

    try:
        return resp.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("接口返回格式异常") from exc
