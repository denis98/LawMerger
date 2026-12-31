"""Anbieter und Modelle: Schlüssel, Auswahl und Aufruf"""
import os
import re
import time
from importlib import import_module
from pathlib import Path
from typing import Callable, NamedTuple

from dotenv import load_dotenv, set_key
from langchain_community.chat_models.deepinfra import ChatDeepInfra
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_groq import ChatGroq

ENV = Path(__file__).parent / ".env"
load_dotenv(ENV, override=True)

# Auswahl in der App: Anzeigename -> "anbieter/modell-id". Neues Modell = neue Zeile, das erste ist vorausgewählt.
MODELS = {
    "Qwen 3.8 27B (Groq)": "groq/qwen/qwen3.8-27b",
    "Claude Opus 5.6 (Anthropic)": "anthropic/claude-opus-5-6",
    "Claude Sonnet 5.6 (Anthropic)": "anthropic/claude-sonnet-5-6",
    "Claude Haiku 5.5 (Anthropic)": "anthropic/claude-haiku-5-5",
    "GPT-6.3 Astra (OpenAI)": "openai/gpt-6.3-astra",
    "GPT-6.2 Sol (OpenAI)": "openai/gpt-6.2-sol",
    "GPT-6 Luna (OpenAI)": "openai/gpt-6-luna",
    "GPT-OSS 120B (Groq)": "groq/openai/gpt-oss-120b",
    "GPT-OSS 20B (Groq)": "groq/openai/gpt-oss-20b",
    "Qwen 3.6 27B (Groq)": "groq/qwen/qwen3.6-27b",
    "Llama 4 Scout (DeepInfra)": "deepinfra/meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "Llama 3.3 70B (DeepInfra)": "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "Gemma 3 27B (DeepInfra)": "deepinfra/google/gemma-3-27b-it",
}

class NotConnected(ValueError):
    pass


def sdk(name):
    """Paket des Anbieters. Erst bei Bedarf geladen, damit die App auch ohne läuft."""
    try:
        return import_module(name)
    except ModuleNotFoundError:
        raise NotConnected(f"Dafür fehlt das Python-Paket „{name}“. Bitte einmal „python3 -m pip install -r requirements.txt“ ausführen.") from None


REFUSED = "Das Modell hat die Antwort verweigert."


def answer(text, model, cut_off, tokens_in, tokens_out):
    message = AIMessage(
        text, response_metadata={"model_name": model, "finish_reason": "length" if cut_off else "stop"},
        usage_metadata={"input_tokens": tokens_in, "output_tokens": tokens_out, "total_tokens": tokens_in + tokens_out})
    return ChatResult(generations=[ChatGeneration(message=message)])


class Claude(BaseChatModel):
    model_name: str

    @property
    def _llm_type(self):
        return "anthropic"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # Ohne temperature, die API lehnt sie ab. Lange Antworten verlangen Streaming.
        # Ohne Ausweichmodell bei Verweigerung (fallbacks): Ein Vergleich würde sonst unbemerkt ein anderes Modell messen.
        with sdk("anthropic").Anthropic().messages.stream(
                model=self.model_name, max_tokens=64000, messages=[{"role": "user", "content": m.content} for m in messages]) as stream:
            done = stream.get_final_message()
        if done.stop_reason == "refusal":
            raise RuntimeError(REFUSED)
        return answer("".join(block.text for block in done.content if block.type == "text"), self.model_name,
                      done.stop_reason in ("max_tokens", "model_context_window_exceeded"), done.usage.input_tokens, done.usage.output_tokens)


class GPT(BaseChatModel):
    model_name: str

    @property
    def _llm_type(self):
        return "openai"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        # store=False: OpenAI hebt Anfrage und Antwort sonst zum späteren Abruf auf.
        done = sdk("openai").OpenAI().responses.create(
            model=self.model_name, input=[{"role": "user", "content": m.content} for m in messages], store=False)
        reason = done.incomplete_details and done.incomplete_details.reason
        if done.error:
            raise RuntimeError(done.error.message)
        if reason == "content_filter" or any(part.type == "refusal" for item in done.output if item.type == "message" for part in item.content):
            raise RuntimeError(REFUSED)
        return answer(done.output_text, self.model_name, done.status == "incomplete", done.usage.input_tokens, done.usage.output_tokens)


class Provider(NamedTuple):
    name: str
    key: str  # Name der Variablen in der .env
    page: str  # Hier legt man einen Schlüssel an
    chat: Callable  # Modell-ID -> Chatmodell
    api: str = ""  # Adresse für die Prüfung des Schlüssels, bei Anthropic leer


PROVIDERS = {
    "anthropic": Provider("Anthropic (Claude)", "ANTHROPIC_API_KEY", "https://platform.claude.com/settings/keys", lambda model: Claude(model_name=model)),
    "openai": Provider("OpenAI (GPT)", "OPENAI_API_KEY", "https://platform.openai.com/api-keys", lambda model: GPT(model_name=model),
                       "https://api.openai.com/v1"),
    # shortcut: 16384 ist das Ausgabelimit der Qwen-Modelle bei Groq, höher setzen, falls lange Gesetze abgeschnitten werden.
    "groq": Provider("Groq", "GROQ_API_KEY", "https://console.groq.com/keys", lambda model: ChatGroq(model_name=model, max_tokens=16384, temperature=0),
                     "https://api.groq.com/openai/v1"),
    "deepinfra": Provider("DeepInfra", "DEEPINFRA_API_TOKEN", "https://deepinfra.com/dash/api_keys",
                          lambda model: ChatDeepInfra(model_name=model, max_tokens=100000, temperature=0), "https://api.deepinfra.com/v1/openai"),
}


def provider_of(model_id):
    return model_id.strip().partition("/")[0]


def connected(provider):
    return bool(os.environ.get(PROVIDERS[provider].key))


def model_config(model_id: str) -> dict:
    """LangGraph-Config, mit der ein Lauf das Modell "anbieter/modell-id" benutzt."""
    provider, _, model = model_id.strip().partition("/")
    if provider not in PROVIDERS or not model:
        raise ValueError(f"'{model_id}' ist ungültig. Erwartet: anbieter/modell-id, Anbieter: {', '.join(PROVIDERS)}")
    if not connected(provider):
        raise NotConnected(f"{PROVIDERS[provider].name} ist noch nicht verbunden. Das geht in der Seitenleiste unter „Anbieter verbinden“ oder mit {PROVIDERS[provider].key} in der .env.")
    return {"recursion_limit": 10_000, "configurable": {"provider": provider, "model": model}}


def ask(prompt, config: RunnableConfig):
    # Anbieter und Modell kommen pro Lauf aus der Config, damit parallele Sitzungen sich nicht beeinflussen.
    chosen = config["configurable"]
    chat = PROVIDERS[chosen["provider"]].chat(chosen["model"])
    for left in reversed(range(5)):
        try:
            return chat.invoke(prompt, config)
        except Exception as e:
            wait = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(e))
            seconds = int(wait[1] or 0) * 60 + float(wait[2]) if wait else 15
            # Ein Lauf stellt viele kurze Anfragen. Das Minutenlimit abwarten, Tageslimit und leeres Guthaben nicht.
            if not left or getattr(e, "status_code", 0) != 429 or seconds >= 90 or "insufficient_quota" in str(e):
                raise
            time.sleep(seconds + 1)


llm = RunnableLambda(ask)


def explain(error):
    """Häufige Fehler der Anbieter auf Deutsch, sonst der Text des Anbieters"""
    status, text = getattr(error, "status_code", 0), str(error)
    if "credit balance" in text or "insufficient_quota" in text:
        return "Beim Anbieter ist kein Guthaben mehr. Es lässt sich in dessen Konsole aufladen."
    return {
        401: "Der Anbieter lehnt den Schlüssel ab. In der Seitenleiste unter „Anbieter verbinden“ lässt er sich ersetzen.",
        403: "Dieser Schlüssel darf das Modell nicht benutzen.",
        404: "Dieses Modell gibt es beim Anbieter nicht, oder dein Zugang ist dafür nicht freigeschaltet.",
        429: f"Das Nutzungslimit beim Anbieter ist erreicht, bitte später noch einmal versuchen. ({text[:200]})",
    }.get(status, text)


def connect(provider, key):
    """Prüft den Schlüssel mit der kostenlosen Modellliste und legt ihn in der .env ab. ValueError, wenn er nicht stimmt."""
    chosen, key = PROVIDERS[provider], key.strip()
    if not key:
        raise ValueError("Bitte einen Schlüssel einfügen.")
    if not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("Das sieht nicht nach einem Schlüssel aus. Er enthält weder Leerzeichen noch Umlaute.")
    # Beide Pakete benennen ihre Fehler gleich.
    package = sdk("openai" if chosen.api else "anthropic")
    options = {"api_key": key, "timeout": 20, "max_retries": 1}
    try:
        (package.OpenAI(base_url=chosen.api, **options) if chosen.api else package.Anthropic(**options)).models.list()
    except package.AuthenticationError:
        raise ValueError(f"{chosen.name} lehnt diesen Schlüssel ab. Ist er vollständig kopiert und noch gültig?") from None
    except package.PermissionDeniedError:
        pass  # Echter Schlüssel mit eingeschränkten Rechten, für Modelle kann er trotzdem gelten.
    except package.APIError as e:
        raise ValueError(f"{chosen.name} antwortet gerade nicht ({type(e).__name__}). Der Schlüssel ist nicht gespeichert, bitte noch einmal versuchen.") from None
    set_key(ENV, chosen.key, key)
    os.environ[chosen.key] = key
