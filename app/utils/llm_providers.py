"""EduBalance Surabaya - lapisan provider LLM yang dapat diganti (OpenAI-compatible atau Anthropic).

Format pesan internal (netral provider):
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id": str, "name": str, "arguments": dict}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}
Definisi tool netral: {"name", "description", "parameters": <JSON schema>}.

API key dibaca dari variabel lingkungan / file .env, tidak pernah ditulis dalam kode.
"""
from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from edu_common import PROJECT_ROOT


class LLMError(RuntimeError):
    """Kegagalan pemanggilan LLM (konfigurasi, jaringan, kuota, dsb.)."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    stop_reason: Optional[str] = None
    usage: Dict = field(default_factory=dict)


def load_env(env_path: Optional[Path] = None) -> None:
    """Memuat .env (jika python-dotenv tersedia). Variabel lingkungan yang sudah ada tidak ditimpa."""
    path = Path(env_path) if env_path else PROJECT_ROOT / ".env"
    try:
        from dotenv import load_dotenv
        if path.exists():
            load_dotenv(path, override=False)
    except ImportError:
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class LLMProvider(ABC):
    name = "base"

    def __init__(self, model: str, temperature: float = 0.2, max_tokens: int = 1200, timeout: float = 60.0, max_retries: int = 2):
        if not model:
            raise LLMError("Nama model LLM belum diatur. Isi variabel lingkungan LLM_MODEL.")
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.timeout, self.max_retries = timeout, max_retries

    @abstractmethod
    def _call(self, system: str, messages: List[Dict], tools: Optional[List[Dict]]) -> LLMResponse: ...

    def chat(self, system: str, messages: List[Dict], tools: Optional[List[Dict]] = None) -> LLMResponse:
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._call(system, messages, tools)
            except LLMError:
                raise
            except Exception as e:  # noqa: BLE001 - dibungkus agar UI dapat menampilkan pesan informatif
                last = e
                if attempt < self.max_retries:
                    time.sleep(1.5 * (2 ** attempt))
        raise LLMError(f"Pemanggilan LLM gagal setelah {self.max_retries + 1} percobaan: {type(last).__name__}: {last}")

    def describe(self) -> Dict:
        return {"provider": self.name, "model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens}


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI dan semua endpoint kompatibel (set LLM_BASE_URL untuk penyedia lain / server lokal)."""
    name = "openai"

    def __init__(self, model, api_key=None, base_url=None, max_tokens_param="max_tokens", **kw):
        super().__init__(model, **kw)
        key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        if not key:
            raise LLMError("API key belum diatur. Isi OPENAI_API_KEY (atau LLM_API_KEY) di environment/.env/st.secrets.")
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMError("Paket 'openai' belum terpasang (pip install openai).") from e
        self.client = OpenAI(api_key=key, base_url=base_url or None, timeout=self.timeout)
        self.max_tokens_param = max_tokens_param

    @staticmethod
    def _convert(system, messages):
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msg = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{"id": t["id"], "type": "function",
                                          "function": {"name": t["name"], "arguments": json.dumps(t["arguments"], ensure_ascii=False)}}
                                         for t in m["tool_calls"]]
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        return out

    def _call(self, system, messages, tools):
        kwargs = {"model": self.model, "messages": self._convert(system, messages), "temperature": self.temperature,
                  self.max_tokens_param: self.max_tokens}
        if tools:
            kwargs["tools"] = [_tool_spec(t) for t in tools]
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = []
        for tc in (msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_parse_error": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        usage = {}
        if getattr(resp, "usage", None):
            usage = {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens}
        return LLMResponse(msg.content or "", calls, resp.choices[0].finish_reason, usage)


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model, api_key=None, **kw):
        super().__init__(model, **kw)
        key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("LLM_API_KEY")
        if not key:
            raise LLMError("API key belum diatur. Isi ANTHROPIC_API_KEY (atau LLM_API_KEY) di environment/.env/st.secrets.")
        try:
            import anthropic
        except ImportError as e:
            raise LLMError("Paket 'anthropic' belum terpasang (pip install anthropic).") from e
        self.client = anthropic.Anthropic(api_key=key, timeout=self.timeout)

    @staticmethod
    def _convert(messages):
        out: List[Dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for t in m.get("tool_calls", []) or []:
                    blocks.append({"type": "tool_use", "id": t["id"], "name": t["name"], "input": t["arguments"]})
                out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    def _call(self, system, messages, tools):
        kwargs = {"model": self.model, "system": system, "messages": self._convert(messages),
                  "max_tokens": self.max_tokens, "temperature": self.temperature}
        if tools:
            kwargs["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        resp = self.client.messages.create(**kwargs)
        text, calls = [], []
        for b in resp.content:
            if b.type == "text":
                text.append(b.text)
            elif b.type == "tool_use":
                calls.append(ToolCall(b.id, b.name, dict(b.input)))
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return LLMResponse("".join(text), calls, resp.stop_reason, usage)


def _tool_spec(t: Dict) -> Dict:
    """Format tool OpenAI-compatible. Parameter objek tanpa properti dihilangkan (ditolak Gemini dengan 400)."""
    fn = {"name": t["name"], "description": t["description"]}
    params = t.get("parameters") or {}
    if params.get("properties"):
        fn["parameters"] = params
    return {"type": "function", "function": fn}


PROVIDERS = {"openai": OpenAICompatibleProvider, "anthropic": AnthropicProvider}


def get_provider(name: Optional[str] = None, model: Optional[str] = None, **overrides) -> LLMProvider:
    """Membuat provider dari argumen atau variabel lingkungan LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL, LLM_TEMPERATURE, LLM_MAX_TOKENS."""
    load_env()
    name = (name or os.environ.get("LLM_PROVIDER") or "").lower()
    if name not in PROVIDERS:
        raise LLMError(f"LLM_PROVIDER harus salah satu dari {sorted(PROVIDERS)}; nilai saat ini: '{name}'.")
    model = model or os.environ.get("LLM_MODEL")
    kw = {"temperature": float(os.environ.get("LLM_TEMPERATURE", 0.2)), "max_tokens": int(os.environ.get("LLM_MAX_TOKENS", 1200))}
    kw.update(overrides)
    if name == "openai":
        kw.setdefault("base_url", os.environ.get("LLM_BASE_URL"))
        kw.setdefault("max_tokens_param", os.environ.get("LLM_MAX_TOKENS_PARAM", "max_tokens"))
    return PROVIDERS[name](model, **kw)


def llm_config_summary() -> Dict:
    """Konfigurasi non-rahasia (tanpa API key) untuk disimpan/ditampilkan."""
    load_env()
    return {"provider": os.environ.get("LLM_PROVIDER"), "model": os.environ.get("LLM_MODEL"),
            "base_url": os.environ.get("LLM_BASE_URL"), "temperature": os.environ.get("LLM_TEMPERATURE", "0.2"),
            "max_tokens": os.environ.get("LLM_MAX_TOKENS", "1200"),
            "api_key_terisi": bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("LLM_API_KEY"))}