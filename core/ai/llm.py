"""OpenAI 兼容的大模型调用封装，默认适配 DeepSeek，也支持豆包、通义千问、本地 Ollama 等。"""

import os
from urllib.parse import urlparse

import requests

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"}


def _api_key(config=None):
    return (((config or {}).get("api_key") or os.getenv("DEEPSEEK_API_KEY", "")) or "").strip()


def _base_url(config=None):
    base_url = (config or {}).get("base_url") or os.getenv("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL
    return str(base_url).strip().rstrip("/")


def _is_local_url(base_url):
    """本地/容器内的 OpenAI 兼容服务（如 Ollama）通常不需要 Key。"""
    return (urlparse(base_url).hostname or "").lower() in _LOCAL_HOSTS


def is_configured(config=None):
    """是否已配置可用的接口：有 Key，或指向无需 Key 的本地 OpenAI 兼容服务（如 Ollama）。"""
    return bool(_api_key(config)) or _is_local_url(_base_url(config))


def chat_completion(messages, config=None, temperature=0.3, timeout=90):
    """调用 /chat/completions 接口，返回模型文本；失败时抛出 RuntimeError。"""
    config = config or {}
    api_key = _api_key(config)
    base_url = _base_url(config)
    if not api_key and not _is_local_url(base_url):
        raise RuntimeError("未配置 API Key")

    model = ((config.get("model") or os.getenv("DEEPSEEK_MODEL") or DEFAULT_MODEL) or "").strip() or DEFAULT_MODEL

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:  # 本地 Ollama 等服务可不需要 Key
        headers["Authorization"] = f"Bearer {api_key}"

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
