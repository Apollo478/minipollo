import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import logging
import time

logger = logging.getLogger(__name__)


class LocalLLMClient:
    def __init__(self,
                 base_url: str = "http://localhost:9931/v1",
                 model: str = "unsloth/Qwen3.5-2B-GGUF:Q4_K_M",
                 timeout: float = 120.0,
                 ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, messages: list[dict[str, str]], temperature: float = 0.8, max_tokens: int = 300, response_format: dict | None = None):
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
        }
        if response_format is not None:
            payload["response_format"] = response_format
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API returned HTTP {
                               exc.code}: {error_body}") from exc
        except URLError as exc:
            raise ConnectionError(
                f"Could not connect to the LLM server: {exc.reason}"
            ) from exc
        elapsed = time.perf_counter() - started
        choices = result.get("choices", [])

        if not choices:
            raise RuntimeError("LLM API returned no choicese")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("LLM returned an empty response")
        timings = result.get("timings", {})
        usage = result.get("usage", {})
        logger.info(
            "LLM request: %.2fs | prompt: %s tokens (%.1f t/s) | "
            "generation: %s tokens (%.1f t/s) | finish: %s",
            elapsed,
            timings.get("prompt_n", usage.get("prompt_tokens", 0)),
            timings.get("prompt_per_second", 0),
            timings.get("predicted_n", usage.get("completion_tokens", 0)),
            timings.get("predicted_per_second", 0),
            choices[0].get("finish_reason", "unknown"),
        )
        return content.strip()

    def is_available(self) -> bool:
        url = f"{self.base_url.rsplit('/v1', 1)[0]}/health"
        try:
            with urlopen(url, timeout=5) as response:
                return response.status == 200
        except (HTTPError, URLError, TimeoutError, OSError):
            return False
