#!/usr/bin/env python3
"""
Interactive terminal chat with BonBon using the full bonbon_llm pipeline:
  Ollama (llama3.2:3b) + RAGRetriever + SafetyCommandFilter + HallucinationGuard + PersonalityLayer.

Usage:
  python3 scripts/chat_bonbon.py
  python3 scripts/chat_bonbon.py --once "What is your name?"
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
LLM_PKG_DIR = ROOT_DIR / "ros2_ws" / "src" / "bonbon_llm"
if str(LLM_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(LLM_PKG_DIR))

from bonbon_llm.config.llm_config import LLMConfig  # noqa: E402
from bonbon_llm.core.ollama_client import OllamaClient  # noqa: E402
from bonbon_llm.core.rag_retriever import RAGRetriever  # noqa: E402
from bonbon_llm.personality.personality_layer import PersonalityLayer  # noqa: E402
from bonbon_llm.prompts.system_prompt import SYSTEM_PROMPT  # noqa: E402
from bonbon_llm.safety.command_filter import FilterStatus, SafetyCommandFilter  # noqa: E402
from bonbon_llm.safety.hallucination_guard import HallucinationGuard  # noqa: E402


def _ensure_ollama(client: OllamaClient) -> bool:
    if client.is_available():
        return True
    ollama_bin = shutil.which("ollama") or "/home/arc/ollama_dist/bin/ollama"
    if not os.path.exists(ollama_bin):
        return False
    print(f"[BonBon] Starting Ollama server ({ollama_bin})...")
    subprocess.Popen(
        [ollama_bin, "serve"],
        stdout=open("/tmp/bonbon_ollama.log", "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    for _ in range(20):
        if client.is_available():
            return True
        time.sleep(0.5)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive terminal chat with BonBon")
    parser.add_argument("--model", default="llama3.2:3b", help="Ollama model name")
    parser.add_argument("--once", default=None, help="Send a single message and exit")
    args = parser.parse_args()

    cfg = LLMConfig()
    cfg.ollama.model = args.model
    cfg.rag.backend = "numpy"  # fast, zero network/HF download overhead for instant CLI startup

    client = OllamaClient(cfg.ollama)
    if not _ensure_ollama(client):
        print("ERROR: Ollama server is not reachable at http://localhost:11434")
        sys.exit(1)

    retriever = RAGRetriever(cfg.rag)
    retriever.load()
    safety_filter = SafetyCommandFilter(cfg.safety_filter)
    guard = HallucinationGuard(cfg.hallucination)
    personality = PersonalityLayer(cfg.personality)

    history: list[dict[str, str]] = []

    print("=" * 64)
    print(f" 🤖 BONBON CHAT (Model: {cfg.ollama.model} | RAG + Safety Active)")
    print(" Type your message and press Enter. Type 'exit' or 'quit' to stop.")
    print("=" * 64)

    def handle_turn(user_text: str) -> None:
        rag_hits = retriever.retrieve(user_text, k=cfg.rag.top_k, threshold=0.15)
        rag_block = ""
        if rag_hits:
            facts = "\n".join(f"- {r.document.text}" for r in rag_hits)
            rag_block = f"\n\nRELEVANT KNOWLEDGE:\n{facts}"

        system_msg = SYSTEM_PROMPT + rag_block
        messages = history[-6:] + [{"role": "user", "content": user_text}]

        resp = client.chat(messages, system=system_msg)
        if not resp.done or not resp.text:
            print(f"\nBonBon: (error: {resp.error or 'no response'})\n")
            return

        filt = safety_filter.filter_text(resp.text)
        if filt.status == FilterStatus.BLOCKED:
            final_text = "I'm sorry, I cannot do that for safety reasons."
            status_note = f"BLOCKED ({filt.reason})"
        else:
            g_res = guard.check(filt.sanitized_text, rag_results=rag_hits)
            safe_raw = g_res.safe_response if not g_res.is_grounded else filt.sanitized_text
            final_text = personality.apply(safe_raw, user_text=user_text, use_affirmation=False)
            status_note = "GROUNDED" if g_res.is_grounded else f"GUARD_ADJUSTED ({','.join(g_res.flagged_claims)})"

        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": final_text})
        print(f"\nBonBon: {final_text}")
        print(f"  [rag={len(rag_hits)} | {status_note} | {resp.latency_ms:.0f}ms]\n")

    if args.once:
        handle_turn(args.once)
        return

    while True:
        try:
            user_text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit", "/bye"):
            print("BonBon: Goodbye! Have a wonderful day.")
            break
        handle_turn(user_text)


if __name__ == "__main__":
    main()
