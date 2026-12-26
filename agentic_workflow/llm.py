from dataclasses import dataclass
import json
import os
import time
from urllib.request import Request, urlopen


@dataclass
class LLMResponse:
    content: str
    model: str
    usage: dict
    latency_seconds: float


class ChatClient:
    def __init__(self, model, base_url, api_key="", timeout=300):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    @classmethod
    def from_mapping(cls, config):
        base_url = config.get("base_url") or os.environ.get(config.get("base_url_env", ""), "")
        if not base_url:
            raise ValueError("model config requires base_url or base_url_env")
        api_key_env = config.get("api_key_env")
        api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        return cls(
            model=config["model"],
            base_url=base_url,
            api_key=api_key,
            timeout=config.get("timeout", 300),
        )

    def complete(self, messages, *, temperature, max_tokens):
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
        started = time.monotonic()
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.load(response)
        content = payload["choices"][0]["message"]["content"]
        return LLMResponse(
            content=content,
            model=payload.get("model", self.model),
            usage=payload.get("usage", {}),
            latency_seconds=time.monotonic() - started,
        )


def parse_json(content):
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return json.loads(text)


def as_list(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("pairs", "sentences", "results", "items"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError("model response must be a JSON array or an object containing one")
