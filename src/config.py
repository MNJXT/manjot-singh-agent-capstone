"""Shared configuration: Ollama model, Langfuse tracing, MCP servers and the tool budget."""
from __future__ import annotations

import os
import shutil
import sys
import uuid
from contextlib import nullcontext
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# --- Local LLM (Ollama) ------------------------------------------------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
NUM_CTX = 8192
TEMPERATURE = 0.0
SEED = 42  # fixed seed + temperature 0 -> repeatable runs

# --- Orchestration -----------------------------------------------------------
RECURSION_LIMIT = 6  # longest path is 5 super-steps (intake -> lookup -> policy -> decision -> respond)

# --- Data --------------------------------------------------------------------
DB_PATH = str((ROOT / os.getenv("ORDERS_DB_PATH", "data/orders.db")).resolve())
AS_OF_DATE = os.getenv("AS_OF_DATE", "2026-12-15")  # simulated "today" so the eval is deterministic

# --- MCP tool budget (<= 4 narrowly typed tools) -----------------------------
SQLITE_MCP_PACKAGE = "mcp-server-sqlite==2025.4.25"
SQLITE_MCP_SDK_PIN = "mcp>=1.6,<2"  # the archived official server breaks on the mcp 2.x SDK
SQLITE_TOOLS = {"read_query"}  # the official server exposes 6 tools; the agent keeps 1
POLICY_TOOLS = {"verify_return_policy", "log_ticket_decision"}  # local FastMCP server
ALLOWED_TOOLS = SQLITE_TOOLS | POLICY_TOOLS
MAX_TOOLS = 4


def mcp_connections() -> dict:
    """stdio connections for langchain-mcp-adapters' MultiServerMCPClient."""
    return {
        "sqlite": {
            "transport": "stdio",
            "command": shutil.which("uvx") or "uvx",
            "args": [
                "--from", SQLITE_MCP_PACKAGE, "--with", SQLITE_MCP_SDK_PIN,
                "mcp-server-sqlite", "--db-path", DB_PATH,
            ],
        },
        "refund_policy": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(ROOT / "src" / "agent" / "mcp_server.py"), "--db", DB_PATH],
        },
    }


def get_llm(**overrides):
    """ChatOllama with the project-wide settings (num_ctx=8192, temperature 0, fixed seed)."""
    from langchain_ollama import ChatOllama

    params = dict(
        model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, num_ctx=NUM_CTX,
        temperature=TEMPERATURE, seed=SEED, reasoning=False,
    )
    params.update(overrides)
    return ChatOllama(**params)


# --- Langfuse ----------------------------------------------------------------
if os.getenv("LANGFUSE_HOST") and not os.getenv("LANGFUSE_BASE_URL"):
    os.environ["LANGFUSE_BASE_URL"] = os.environ["LANGFUSE_HOST"]


def langfuse_enabled() -> bool:
    pk, sk = os.getenv("LANGFUSE_PUBLIC_KEY", ""), os.getenv("LANGFUSE_SECRET_KEY", "")
    return pk.startswith("pk-lf-") and sk.startswith("sk-lf-") and "..." not in pk + sk


def get_langfuse():
    """The shared Langfuse client, or None when keys are not configured."""
    if not langfuse_enabled():
        return None
    from langfuse import get_client

    return get_client()


def get_langfuse_handler():
    """Langfuse CallbackHandler for LangChain/LangGraph (None when tracing is off)."""
    if not langfuse_enabled():
        return None
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


def trace_attributes(**attrs):
    """Propagate trace-level attributes (session_id, user_id, tags, ...) to every span."""
    if not langfuse_enabled():
        return nullcontext()
    from langfuse import propagate_attributes

    return propagate_attributes(**attrs)


def new_request_id() -> str:
    return "REQ-" + uuid.uuid4().hex[:8].upper()
