"""Command line entry point.

    researchmind run "your question" --strategy hierarchical --provider ollama
    researchmind search "vision language action models"      # retrieval only, no LLM needed
    researchmind check                                         # config + provider sanity check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from researchmind.utils.config import load_all
from researchmind.utils.logging import setup_logging


def _cmd_run(args: argparse.Namespace) -> int:
    from researchmind.orchestration.builder import build_context
    from researchmind.orchestration.coordination import run_research, save_outputs, summarize

    question = args.question or load_all()["experiments"]["demo_question"]
    out_dir = Path(os.environ.get("RESEARCHMIND_OUTPUT_DIR", "outputs")) / "reports"
    ctx = build_context(args.provider, trace_path=out_dir / "traces.jsonl")
    state = run_research(question, ctx, strategy=args.strategy)
    run_dir = save_outputs(state, out_dir)
    print(json.dumps(summarize(state), indent=2))
    print(f"\nOutputs written to {run_dir}", file=sys.stderr)
    return 0 if state.get("report") else 1


def _cmd_search(args: argparse.Namespace) -> int:
    from researchmind.agents.literature import collect
    from researchmind.orchestration.builder import build_context

    ctx = build_context(args.provider)
    papers, errors = collect([args.query], args.query, ctx)
    for p in papers:
        print(f"{p.relevance_score:.3f}  {p.year}  {p.title}  [{', '.join(p.sources)}]")
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    print(f"\n{len(papers)} papers, {len(ctx.retriever.store)} chunks indexed", file=sys.stderr)
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from researchmind.models.llm_factory import build_provider

    cfg = load_all()
    llm = build_provider(cfg["models"], args.provider)
    print(f"provider={llm.name} model={llm.model}")
    resp = llm.complete([{"role": "user", "content": "Reply with the single word: ready"}])
    print("LLM replied:", resp.text.strip()[:80], resp.usage.model_dump())
    return 0


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = argparse.ArgumentParser(prog="researchmind")
    parser.add_argument("--provider", default=None, help="provider name from configs/models.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a research workflow")
    r.add_argument("question", nargs="?", help="defaults to the demo question")
    r.add_argument("--strategy", default="hierarchical",
                   choices=["hierarchical", "single_agent"])
    r.set_defaults(fn=_cmd_run)
    s = sub.add_parser("search", help="literature retrieval only")
    s.add_argument("query")
    s.set_defaults(fn=_cmd_search)
    c = sub.add_parser("check", help="verify the LLM provider is reachable")
    c.set_defaults(fn=_cmd_check)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
