#!/usr/bin/env python3
"""
cli.py
------
Interactive terminal chat client for the Local LLM Edge API.
Works without the frontend â useful on headless edge devices.

Usage:
  # Chat with the running API (default: localhost:8000)
  python scripts/cli.py --username admin --password admin123

  # Set a custom system prompt
  python scripts/cli.py --system "You are a Python expert."

  # Talk to Ollama directly (bypass FastAPI)
  python scripts/cli.py --direct

  # Point to a remote edge device
  python scripts/cli.py --api-url http://192.168.1.50:8000 --username admin --password admin123

Commands in the chat:
  /help     â show commands
  /clear    â clear chat history
  /model    â show current model
  /rag      â switch to RAG (document Q&A) mode
  /ingest   â ingest a .txt file into RAG
  /quit     â exit
"""

import argparse
import getpass
import json
import os
import sys
import time

try:
    import requests
except ImportError:
    print("[ERROR] requests not installed. Run: pip install requests")
    sys.exit(1)


# --------------------------------------------------------------------------- #
#  Terminal colours (works on Linux / macOS / Windows 10+)                    #
# --------------------------------------------------------------------------- #

RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
PURPLE = "\033[35m"
CYAN   = "\033[36m"
GREEN  = "\033[32m"
YELLOW = "\033[33m"
RED    = "\033[31m"
GRAY   = "\033[90m"


def c(text, colour):
    return f"{colour}{text}{RESET}"


# --------------------------------------------------------------------------- #
#  API client                                                                  #
# --------------------------------------------------------------------------- #

class EdgeLLMClient:
    def __init__(
        self,
        api_url: str,
        direct_ollama: bool = False,
        ollama_url: str = "http://localhost:11434",
        token: str | None = None,
    ):
        self.api_url = api_url.rstrip("/")
        self.direct = direct_ollama
        self.ollama_url = ollama_url.rstrip("/")
        self.token = token

    def set_token(self, token: str):
        self.token = token

    def _auth_headers(self, json_body: bool = False) -> dict:
        headers = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    def login(self, username: str, password: str) -> dict:
        if self.direct:
            return {"access_token": None, "user": {"username": "direct"}}

        resp = requests.post(
            f"{self.api_url}/api/auth/login",
            data={"username": username, "password": password},
            timeout=15,
        )
        data = resp.json()
        if not resp.ok:
            raise RuntimeError(data.get("detail", "Login failed"))
        self.token = data["access_token"]
        return data

    def health(self) -> dict:
        try:
            r = requests.get(f"{self.api_url}/api/health", timeout=3)
            return r.json()
        except Exception:
            return {"status": "error", "active_model": "unknown", "message": "API unreachable"}

    def chat_stream(self, message: str, system: str) -> str:
        """Stream tokens, print them live, return full response."""
        if self.direct:
            return self._direct_generate(message, system)

        full = ""
        try:
            with requests.post(
                f"{self.api_url}/api/chat/stream",
                json={"message": message, "system": system},
                headers=self._auth_headers(json_body=True),
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    text = line.decode("utf-8")
                    if not text.startswith("data: "):
                        continue
                    token = text[6:]
                    if token in ("[DONE]", ""):
                        continue
                    if token.startswith("[ERROR]"):
                        print(c(f"\n{token}", RED))
                        break
                    print(token, end="", flush=True)
                    full += token
        except KeyboardInterrupt:
            print(c("\n[interrupted]", YELLOW))
        except Exception as exc:
            print(c(f"\n[stream error: {exc}]", RED))

        print()
        return full

    def _direct_generate(self, prompt: str, system: str) -> str:
        """Talk directly to Ollama (bypasses FastAPI)."""
        payload = {
            "model":  os.getenv("MODEL_NAME", "mistral"),
            "prompt": prompt,
            "system": system,
            "stream": True,
            "options": {"num_predict": 512, "temperature": 0.7},
        }
        full = ""
        try:
            with requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload, stream=True, timeout=120,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = chunk.get("response", "")
                    print(token, end="", flush=True)
                    full += token
                    if chunk.get("done"):
                        break
        except KeyboardInterrupt:
            print(c("\n[interrupted]", YELLOW))
        print()
        return full

    def ask_rag(self, question: str) -> dict:
        r = requests.post(
            f"{self.api_url}/api/rag/ask",
            json={"question": question, "show_sources": True},
            headers=self._auth_headers(json_body=True),
            timeout=120,
        )
        return r.json()

    def ingest_file(self, path: str) -> dict:
        with open(path, "rb") as f:
            r = requests.post(
                f"{self.api_url}/api/rag/ingest/file",
                files={"file": (os.path.basename(path), f, "text/plain")},
                headers=self._auth_headers(),
                timeout=30,
            )
        return r.json()

    def list_models(self) -> list[str]:
        try:
            r = requests.get(
                f"{self.api_url}/api/models",
                headers=self._auth_headers(),
                timeout=5,
            )
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []


# --------------------------------------------------------------------------- #
#  CLI                                                                         #
# --------------------------------------------------------------------------- #

HELP_TEXT = f"""
{c('Commands:', BOLD)}
  {c('/help',   CYAN)}     Show this help
  {c('/clear',  CYAN)}     Clear chat history
  {c('/model',  CYAN)}     Show active model and pulled models
  {c('/rag',    CYAN)}     Toggle RAG (document Q&A) mode
  {c('/ingest', CYAN)}  <path>   Ingest a .txt file into the document store
  {c('/system', CYAN)}  <text>   Change the system prompt mid-conversation
  {c('/quit',   CYAN)}     Exit

  Press {c('Ctrl+C', YELLOW)} or {c('Ctrl+D', YELLOW)} to exit at any time.
  Press {c('Enter', YELLOW)} on an empty line to cancel the current input.
"""


def print_banner(client: EdgeLLMClient):
    health = client.health()
    status_colour = GREEN if health["status"] == "ok" else YELLOW if health["status"] == "degraded" else RED
    print(f"""
{c('ââââââââââââââââââââââââââââââââââââââââ', PURPLE)}
{c('â   Local LLM Edge â Terminal Chat    â', PURPLE)}
{c('ââââââââââââââââââââââââââââââââââââââââ', PURPLE)}

  Model  : {c(health.get('active_model', 'unknown'), CYAN)}
  Status : {c(health.get('status', 'unknown'), status_colour)}
  API    : {c(client.api_url, GRAY)}
  Note   : {c(health.get('message', ''), GRAY)}

  Type {c('/help', CYAN)} for commands. {c('Ctrl+D', YELLOW)} to exit.
""")


def main():
    parser = argparse.ArgumentParser(description="Terminal chat client for Local LLM Edge API.")
    parser.add_argument("--api-url",  default="http://localhost:8000", help="FastAPI base URL")
    parser.add_argument("--system",   default="You are a helpful assistant.", help="System prompt")
    parser.add_argument("--direct",   action="store_true", help="Talk directly to Ollama (bypass FastAPI)")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama URL for --direct mode")
    parser.add_argument("--username", help="API username for authenticated mode")
    parser.add_argument("--password", help="API password for authenticated mode")
    parser.add_argument("--token", help="Bearer token for authenticated mode")
    args = parser.parse_args()

    client = EdgeLLMClient(args.api_url, args.direct, args.ollama_url, args.token)
    system = args.system
    rag_mode = False

    if not args.direct:
        if not client.token:
            username = args.username or os.getenv("HOSPITAL_AI_USERNAME") or os.getenv("EDGE_LLM_USERNAME")
            password = args.password or os.getenv("HOSPITAL_AI_PASSWORD") or os.getenv("EDGE_LLM_PASSWORD")

            if not username and sys.stdin.isatty():
                username = input("Username: ").strip()
            if username and not password and sys.stdin.isatty():
                password = getpass.getpass("Password: ")

            if not username or not password:
                print(c(
                    "API mode requires credentials. Use --username/--password, --token, "
                    "or pass --direct to talk to Ollama.",
                    RED,
                ))
                sys.exit(1)

            try:
                auth = client.login(username, password)
                print(c(f"Signed in as {auth['user']['username']}", GREEN))
            except Exception as exc:
                print(c(f"Login failed: {exc}", RED))
                sys.exit(1)

    print_banner(client)

    while True:
        try:
            mode_label = c("[RAG] ", YELLOW) if rag_mode else ""
            user_input = input(f"{mode_label}{c('You', CYAN)}{c('>', GRAY)} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(c("\n\nGoodbye!", GRAY))
            break

        if not user_input:
            continue

        # ââ Commands ââââââââââââââââââââââââââââââââââââââââââââââââââââââ #
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd   = parts[0].lower()
            arg   = parts[1] if len(parts) > 1 else ""

            if cmd == "/quit":
                print(c("Goodbye!", GRAY))
                break

            elif cmd == "/help":
                print(HELP_TEXT)

            elif cmd == "/clear":
                os.system("cls" if os.name == "nt" else "clear")
                print_banner(client)

            elif cmd == "/model":
                models = client.list_models()
                print(c(f"\nActive : {client.health().get('active_model')}", CYAN))
                print(c(f"Pulled : {', '.join(models) if models else 'none'}", GRAY))
                print(c(f"Change model: set MODEL_NAME=<name> in .env\n", GRAY))

            elif cmd == "/rag":
                rag_mode = not rag_mode
                state = c("ON â ask questions about your documents", GREEN) if rag_mode else c("OFF â standard chat", GRAY)
                print(c(f"\nRAG mode: {state}", BOLD))
                if rag_mode:
                    print(c("Use /ingest <path.txt> to add documents.\n", GRAY))

            elif cmd == "/ingest":
                if not arg:
                    print(c("Usage: /ingest <path/to/file.txt>", RED))
                elif not os.path.exists(arg):
                    print(c(f"File not found: {arg}", RED))
                else:
                    print(c(f"Ingesting {arg}â¦", GRAY))
                    try:
                        result = client.ingest_file(arg)
                        print(c(
                            f"â Indexed {result['chunks_indexed']} chunks from '{result['source']}'. "
                            f"Total in store: {result['total_docs_in_store']}\n",
                            GREEN,
                        ))
                    except Exception as e:
                        print(c(f"Ingest failed: {e}\n", RED))

            elif cmd == "/system":
                if arg:
                    system = arg
                    print(c(f"System prompt updated: {system}\n", GREEN))
                else:
                    print(c(f"Current system prompt: {system}\n", GRAY))

            else:
                print(c(f"Unknown command: {cmd}. Type /help for commands.\n", RED))

            continue

        # ââ Chat / RAG ââââââââââââââââââââââââââââââââââââââââââââââââââââ #
        t0 = time.perf_counter()
        print(f"\n{c('AI', PURPLE)}{c('>', GRAY)} ", end="", flush=True)

        if rag_mode:
            try:
                result = client.ask_rag(user_input)
                print(result.get("answer", ""))
                sources = result.get("sources", [])
                if sources:
                    print(c(f"\n  Sources used ({len(sources)}):", GRAY))
                    for s in sources:
                        print(c(f"    [{s['source']} chunk {s['chunk_index']}] score={s['score']} â {s['snippet'][:60]}â¦", GRAY))
            except Exception as e:
                print(c(f"RAG error: {e}", RED))
        else:
            client.chat_stream(user_input, system)

        elapsed = time.perf_counter() - t0
        print(c(f"  ({elapsed:.1f}s)\n", GRAY))


if __name__ == "__main__":
    main()
