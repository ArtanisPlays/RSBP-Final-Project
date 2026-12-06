"""Interactive CLI demo for the D&D 5e SRD 5.1 Neuro-Symbolic KBS (Qwen3-0.6B + RDF/OWL + SWI-Prolog)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from rich.console import Console
from rich.panel import Panel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import SRDRetriever, run_baseline_llm_only, run_baseline_llm_rag
from src.kbs_engine import DnDKBSEngine
from src.llm_client import DEFAULT_MODEL_ID, Qwen3Client
from src.pipeline import NeuroSymbolicPipeline


console = Console()


def show_proposed(pipeline: NeuroSymbolicPipeline, question: str) -> None:
    res = pipeline.run(question, greedy=False, seed=42)
    console.print(Panel(res.explanation, title=f"Proposed LLM + KBS | Verdict: {res.verdict}", border_style="green"))
    console.print(
        Panel(
            "\n".join(f"- {s}" for s in res.kbs_result.proof_trace)
            + f"\n\nExtracted JSON: {res.kbs_result.extracted_facts.model_dump(exclude_none=True)}"
            + f"\nFallback Used: {res.used_fallback} ({res.guardrail_reasons})",
            title="Symbolic Proof Trace & Audit",
            border_style="cyan",
        )
    )


def show_compare(
    client: Qwen3Client,
    retriever: SRDRetriever,
    pipeline: NeuroSymbolicPipeline,
    question: str,
) -> None:
    b1 = run_baseline_llm_only(client, question, greedy=False, seed=42)
    b2 = run_baseline_llm_rag(client, retriever, question, greedy=False, seed=42)
    prop = pipeline.run(question, greedy=False, seed=42)

    console.print(Panel(b1.text, title=f"Baseline 1 (LLM only) | Verdict: {b1.verdict} | Loop={b1.loop_detected}", border_style="red"))
    console.print(Panel(b2.text, title=f"Baseline 2 (LLM + RAG) | Verdict: {b2.verdict} | Loop={b2.loop_detected}", border_style="yellow"))
    console.print(Panel(prop.explanation, title=f"Proposed (LLM + KBS) | Verdict: {prop.verdict} | Fallback={prop.used_fallback}", border_style="green"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo CLI for D&D 5e SRD 5.1 Neuro-Symbolic KBS")
    parser.add_argument("--question", "-q", default="", help="Single question to evaluate")
    parser.add_argument("--compare", action="store_true", help="Compare Baseline 1, Baseline 2 (RAG), and Proposed LLM+KBS")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    args = parser.parse_args()

    console.print(f"[bold]Loading {args.model} and RDF/OWL + SWI-Prolog KBS...[/bold]")
    client = Qwen3Client(model_id=args.model)
    kbs = DnDKBSEngine()
    pipeline = NeuroSymbolicPipeline(client, kbs)
    retriever = SRDRetriever() if args.compare else None

    if args.question:
        if args.compare:
            assert retriever is not None
            show_compare(client, retriever, pipeline, args.question)
        else:
            show_proposed(pipeline, args.question)
        return

    console.print("[bold cyan]Interactive D&D 5e SRD 5.1 Rules Judge (type 'exit' to quit)[/bold cyan]")
    while True:
        q = console.input("\n[bold]Question>[/bold] ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        if args.compare:
            assert retriever is not None
            show_compare(client, retriever, pipeline, q)
        else:
            show_proposed(pipeline, q)


if __name__ == "__main__":
    main()
