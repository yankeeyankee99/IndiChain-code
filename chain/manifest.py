"""Source manifest and stage clock. Declarative only: no query, writing, or
judgement is changed by this module.

The manifest answers one question a reviewer can ask of any run: which external
sources were used, which of them actually have a historical version, and what
date control applied. Sources without a historical version are marked as such
rather than being silently described as frozen.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "indichain-source-manifest/1"

_CODE_FILES = (
    "axis_live.py", "libraries.py", "endpoint_check.py", "intersect.py",
    "cache.py", "manifest.py", "date_resolver.py", "intake.py",
)


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _git_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True,
            text=True, timeout=5, check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def code_fingerprint() -> dict:
    here = Path(__file__).resolve().parent
    root = here.parent
    return {
        "git_commit": _git_commit(root),
        "files": {name: _sha256(here / name) for name in _CODE_FILES},
    }


def source_declarations(*, as_of, model_snapshot: str, mesh_historical: bool = False,
                        mesh_version: str | None = None) -> list[dict]:
    """Declarations, not measurements. `historical: false` is an honest answer."""
    freeze = as_of.isoformat() if as_of else None
    mesh_version = mesh_version or "live current graph"
    return [
        {
            "name": "MeSH RDF SPARQL",
            "kind": "controlled_vocabulary",
            "endpoint": "https://id.nlm.nih.gov/mesh/sparql",
            "used_for": "disease preferred name, entry terms, tree numbers",
            "version": mesh_version,
            "version_policy": "no year parameter sent; current graph by default",
            "historical": mesh_historical,
            "date_control": None,
            "note": "NLM retains at most three versioned graphs and none before 2015 MeSH.",
        },
        {
            "name": "NCBI Entrez MeSH",
            "kind": "controlled_vocabulary",
            "endpoint": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=mesh",
            "used_for": "endpoint writing forms and identity records",
            "version": mesh_version,
            "version_policy": "no version parameter available",
            "historical": mesh_historical,
            "date_control": None,
            "note": "This is the vocabulary database, not PubMed citation indexing.",
        },
        {
            "name": "UniProt REST",
            "kind": "controlled_vocabulary",
            "endpoint": "https://rest.uniprot.org/uniprotkb/search",
            "used_for": "gene and protein aliases in concept forms",
            "version": "live current release",
            "version_policy": "no as_of / release / version parameter available",
            "historical": False,
            "date_control": None,
            "note": "UniSave holds per-entry versions but is not a date-addressable whole-database API.",
        },
        {
            "name": "PubMed E-utilities",
            "kind": "literature",
            "endpoint": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/",
            "used_for": "opening pool, pair_count, every hop's linking sentences",
            "version": None,
            "version_policy": "search-layer date filter; no database snapshot",
            "historical": False,
            "date_control": f"datetype=pdat, mindate=1800/01/01, maxdate={freeze}" if freeze else "none",
        },
        {
            "name": "Europe PMC",
            "kind": "literature",
            "endpoint": "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            "used_for": "literature source and day-level date completion",
            "version": None,
            "version_policy": "search-layer date filter; no database snapshot",
            "historical": False,
            "date_control": f"FIRST_PDATE:[* TO {freeze}]" if freeze else "none",
        },
        {
            "name": "Bohrium paper search",
            "kind": "literature",
            "endpoint": "https://open.bohrium.com/openapi/v2/paper/rag/pass/keyword",
            "used_for": "semantic opening recall and literature-form candidates",
            "version": None,
            "version_policy": "request carries no date field; recall uses the live index",
            "historical": False,
            "date_control": f"post-hoc rejection of papers published after {freeze}" if freeze else "none",
            "note": "The candidate set is decided by the live index; only admission is date-gated.",
        },
        {
            "name": "LLM gateway",
            "kind": "model",
            "endpoint": "model gateway / coding plan",
            "used_for": "writing generation, select_ends, proposals, evidence labels, identity judgement",
            "model_snapshot": model_snapshot,
            "version": model_snapshot,
            "version_policy": "fixed snapshot name; no date-addressable historical version",
            "historical": False,
            "date_control": None,
            "note": "Proposes only. Every admitted sentence must pass a pre-freeze verbatim PubMed gate.",
        },
    ]


class StageClock:
    """Wall-clock checkpoints. Prints and records; changes no control flow."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.last = self.started
        self.stages: dict[str, dict] = {}

    def mark(self, name: str) -> None:
        now = time.monotonic()
        self.stages[name] = {
            "seconds": round(now - self.last, 3),
            "elapsed": round(now - self.started, 3),
        }
        self.last = now
        print(f"stage {name} +{self.stages[name]['seconds']}s (total {self.stages[name]['elapsed']}s)", flush=True)


def build_manifest(*, target: str, mesh: str, as_of, opening_mode: str,
                   model_snapshot: str, cache_settings: dict,
                   clock: StageClock, mesh_historical: bool = False,
                   mesh_version: str | None = None, node_forms: str = "off") -> dict:
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pair": {
            "target": target,
            "mesh": mesh,
            "as_of": as_of.isoformat() if as_of else None,
            "opening_mode_requested": opening_mode,
        },
        "code": code_fingerprint(),
        "cache": cache_settings,
        "switches": {
            "node_forms": node_forms,
            "compa": "on" if os.environ.get("INDICHAIN_COMPA", "off").strip().lower() in {"on", "1", "true"} else "off",
            "llm_timeout": int(os.environ.get("INDICHAIN_LLM_TIMEOUT") or 900),
            "retry_delay": int(os.environ.get("INDICHAIN_RETRY_DELAY") or 90),
        },
        "stages": dict(clock.stages),
        "sources": source_declarations(
            as_of=as_of, model_snapshot=model_snapshot,
            mesh_historical=mesh_historical, mesh_version=mesh_version,
        ),
        "pending_ablations": [
            "MeSH historical vocabulary by as_of.year (descYYYY.xml) - optional, not required "
            "for correctness: every admitted sentence still passes the pre-freeze verbatim "
            "PubMed gate, so a later vocabulary cannot admit future knowledge; it only "
            "affects node writings and identity trees",
        ],
    }


def write_manifest(out_dir: Path, manifest: dict) -> Path:
    path = Path(out_dir) / "run_meta.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
