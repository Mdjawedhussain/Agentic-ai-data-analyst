"""LLM access with lazy provider imports. Switch providers via .env:

LLM_PROVIDER=groq   -> Groq API (requires GROQ_API_KEY)
LLM_PROVIDER=gemini -> Google Gemini API (requires GOOGLE_API_KEY)
LLM_PROVIDER=ollama -> Local Ollama server (requires running Ollama)
LLM_PROVIDER=fake   -> Scripted LLM for offline tests & simulations
"""

import json
import os
import time
import urllib.request

from dotenv import load_dotenv

load_dotenv()


class LLM:
    """Base class. Subclasses implement _complete(). `calls` counts LLM usage."""

    def __init__(self):
        self.calls = 0

    def complete(self, prompt: str, system: str = "") -> str:
        self.calls += 1
        return self._complete(prompt, system)

    def _complete(self, prompt: str, system: str = "") -> str:
        raise NotImplementedError


def _retry(fn, tries=5):
    """Exponential backoff for API rate limits."""
    delay = 2

    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            msg = str(e)
            limited = (
                "429" in msg
                or "RESOURCE_EXHAUSTED" in msg
                or "rate_limit" in msg.lower()
                or "rate limit" in msg.lower()
            )

            if not limited or i == tries - 1:
                raise

            time.sleep(delay)
            delay *= 2


class GroqLLM(LLM):
    def __init__(self, model=None):
        super().__init__()
        from langchain_groq import ChatGroq

        self.client = ChatGroq(
            model=model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY"),
        )

    def _complete(self, prompt, system=""):
        from langchain_core.messages import HumanMessage, SystemMessage

        msgs = (
            [SystemMessage(content=system)] if system else []
        ) + [HumanMessage(content=prompt)]

        response = _retry(lambda: self.client.invoke(msgs))
        content = response.content

        if isinstance(content, list):
            content = "".join(
                c.get("text", "") if isinstance(c, dict) else str(c)
                for c in content
            )

        return content


class GeminiLLM(LLM):
    def __init__(self, model=None):
        super().__init__()
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.client = ChatGoogleGenerativeAI(
            model=model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            temperature=0,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            transport="rest",
        )

    def _complete(self, prompt, system=""):
        from langchain_core.messages import HumanMessage, SystemMessage

        msgs = (
            [SystemMessage(content=system)] if system else []
        ) + [HumanMessage(content=prompt)]

        response = _retry(lambda: self.client.invoke(msgs))
        content = response.content

        if isinstance(content, list):
            content = "".join(
                c.get("text", "") if isinstance(c, dict) else str(c)
                for c in content
            )

        return content


class OllamaLLM(LLM):
    def __init__(self, model=None, base_url=None):
        super().__init__()
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")

    def _complete(self, prompt, system=""):
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("message", {}).get("content", "")


class FakeLLM(LLM):
    """Scripted LLM for tests and deterministic offline simulations: responder(prompt, system) -> str."""

    def __init__(self, responder):
        super().__init__()
        self.responder = responder

    def _complete(self, prompt, system=""):
        return self.responder(prompt, system)


def get_llm() -> LLM:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise ValueError(
                "GROQ_API_KEY is missing. Add it to your .env file."
            )
        return GroqLLM()

    if provider == "gemini":
        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError(
                "GOOGLE_API_KEY is missing. Add it to your .env file."
            )
        return GeminiLLM()

    if provider == "ollama":
        return OllamaLLM()

    if provider == "fake":
        raise ValueError(
            "Use FakeLLM(responder) directly when running offline tests or simulations."
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")