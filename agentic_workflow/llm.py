from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_project_env(path=ENV_FILE):
    """Load simple KEY=VALUE entries without executing the local .env file."""
    path = Path(path)
    if not path.exists():
        return
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{line_number}: expected KEY=VALUE")
        name, value = line.split("=", 1)
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"{path}:{line_number}: invalid environment variable name")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if value:
            os.environ.setdefault(name, value)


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
        load_project_env()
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
