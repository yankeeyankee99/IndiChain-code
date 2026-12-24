#!/usr/bin/env python3
"""CLI entry for IndiChain v3.1 (Shared Evidence DAG mechanism-chain engine with Dual-Mode Grounding Switch).

Modes:
  --mode benchmark  (default) Strict retrospective anti-leakage mode: every proposed anchor & branch MUST be
                    deterministically attested in the retrieved pre-cutoff sentences presented to the LLM;
                    any ungrounded prior-knowledge brainstormed term is blocked before search.
  --mode discovery  Prospective real-world target exploration mode: allows 1-2 cross-disciplinary biomedical
                    hypotheses per step alongside retrieved cues, verified strictly against verbatim literature.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine.dag import VALID_MODES, run_dag_chain  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IndiChain v3.1: Shared Evidence DAG mechanism-chain builder")
    parser.add_argument("--target", default="", help="Target gene/protein name (e.g. PCSK9)")
    parser.add_argument("--mesh", default="", help="Disease MeSH descriptor ID (e.g. D006937)")
    parser.add_argument("--as-of", default="2026-04-30", help="Knowledge cutoff date YYYY-MM-DD")
    parser.add_argument("--scope", default="", help="Optional nominate scope YAML path")
    parser.add_argument(
        "--mode",
        choices=VALID_MODES,
        default="benchmark",
        help="Proposal grounding mode: 'benchmark' (default, 100%% strict text-grounded) or 'discovery' (prospective exploration)",
    )
    parser.add_argument("--out", required=True, help="Output directory for run artifacts")
    args = parser.parse_args(argv)

    target = args.target.strip()
    mesh = args.mesh.strip()
    as_of_str = args.as_of.strip()

    if args.scope:
        import yaml
        data = yaml.safe_load(Path(args.scope).read_text(encoding="utf-8")) or {}
        target = target or str(data.get("target") or (data.get("target_names") or [""])[0]).strip()
        mesh = mesh or str(data.get("disease_mesh") or "").strip()
        if data.get("as_of"):
            as_of_str = str(data["as_of"]).strip()

    if not target or not mesh:
        parser.error("Provide --target and --mesh (or --scope)")

    cutoff = date.fromisoformat(as_of_str) if as_of_str else None
    run_dag_chain(Path(args.out), target=target, mesh=mesh, as_of=cutoff, mode=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
