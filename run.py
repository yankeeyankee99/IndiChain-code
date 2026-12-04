"""Campaign entry. Target name and freeze date in. One batch directory out.

A batch lives at campaigns/<target>/<timestamp>/.
The freeze date is the one typed for this run. It is not taken from the target name.
nominate, the mechanism lists, and chain all use that date.
nominate runs four complementary rounds in parallel, then one gap round.
One semantic merge groups disease names and selects five. MeSH is optional for
nomination; chain scopes keep only candidates whose MeSH resolves.
chain reads those scopes and writes only this batch's chains/.
verify runs three agents on the target's old-indication set and writes batch/verify/.
audit applies verify's decisions and writes the known set.
Every target gets a generated biological context before nomination.
score reads only that batch's chains/ and writes score/ there.

Historical files under chain/data and chain/top5 are not a batch.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
MODEL = "deepseek-v4-pro"
# Background generation carries a long reasoning trace on this gateway; the
# budget must cover the trace plus the visible paragraph, and a truncated turn
# is retried rather than failing the whole batch.
CONTEXT_MAX_TOKENS = 64000
CONTEXT_MAX_TRIES = 3


def _check_date(value: str) -> str:
    value = value.strip()
    if not value:
        return ""
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        raise SystemExit(f"as-of must be YYYY-MM-DD: {value}")
    return value


def _run(cmd: list[str], cwd: Path) -> None:
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd))
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def resume_model(batch: Path, default: str) -> str:
    """A resumed batch keeps the model its rounds were nominated with.

    --batch without --model must not silently fall back to the default, or the
    resumed nominate / merge / mesh stages would call a different model than
    the rounds already on disk.
    """
    try:
        meta = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return str(meta.get("model") or default) or default


def resolve_batch(raw: str) -> Path:
    """--batch may be relative, but child stages run with a different cwd.

    Without an absolute path the prompt and round folders handed to those
    children are looked up under nominate/ instead of the batch.
    """
    return Path(raw).resolve()


def open_batch(target: str, as_of: str, stamp: str = "") -> Path:
    as_of = _check_date(as_of)
    if not as_of:
        raise SystemExit("pass --as-of YYYY-MM-DD")
    name = _campaign_name(target)
    when = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    if MODEL != "deepseek-v4-pro":
        when = f"{when}-{_campaign_name(MODEL)}"
    batch = ROOT / "campaigns" / name / when
    if batch.exists():
        raise SystemExit(f"batch already exists: {batch}")
    (batch / "nominate").mkdir(parents=True)
    (batch / "chains").mkdir(parents=True)
    meta = {
        "target": target,
        "model": MODEL,
        "thinking": "enabled",
        "as_of": as_of,
    }
    (batch / "batch.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return batch


def _swap_context(text: str, name: str, end_marker: str) -> str:
    """Another target keeps the skeleton and receives its own biological context."""
    marker = "Biological context\n"
    start = text.find(marker)
    end = text.find(end_marker)
    if start < 0 or end < start:
        return text.replace("Kv1.3", name)
    head = text[:start].replace("Kv1.3", name)
    tail = text[end:].replace("Kv1.3", name)
    return head + marker + "<<<BIOLOGICAL_CONTEXT>>>\n" + tail


def nominate_prompt(batch: Path, target: str, source: Path | None = None) -> Path:
    """Nomination reads one prompt and prompt4_lists.md. The batch supplies the freeze date."""
    src = source or (ROOT / "nominate" / "prompt4.md")
    lists_src = ROOT / "nominate" / "prompt4_lists.md"
    if not src.is_file() or not lists_src.is_file():
        raise SystemExit(f"nomination prompts missing beside {src}")
    meta_path = batch / "batch.json"
    if not meta_path.is_file():
        raise SystemExit(f"not a batch: {batch}")
    as_of = str(json.loads(meta_path.read_text(encoding="utf-8")).get("as_of") or "")
    if not as_of:
        raise SystemExit("pass --as-of YYYY-MM-DD")
    name = target.strip()
    if not name:
        raise SystemExit("nomination needs a target name")

    def prepare(text: str, end_marker: str) -> str:
        del end_marker
        # Every target leaves the marker; fill_context generates it from the freeze date.
        if "<<<TARGET>>>" in text:
            text = text.replace("<<<TARGET>>>", name)
        if "<<<AS_OF>>>" not in text:
            raise SystemExit("prompt is missing <<<AS_OF>>>")
        return text.replace("<<<AS_OF>>>", as_of)

    dest = batch / "nominate" / "prompt4.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(prepare(src.read_text(encoding="utf-8"), "\nClosed mechanism lists"), encoding="utf-8")
    dest.with_name("prompt4_lists.md").write_text(
        prepare(lists_src.read_text(encoding="utf-8"), "\nUse these headings"),
        encoding="utf-8",
    )
    return dest


def _campaign_name(target: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in target.strip()) or "target"


def latest_ready_batch(target: str) -> Path:
    root = ROOT / "campaigns" / _campaign_name(target)
    if not root.is_dir():
        raise SystemExit(f"no campaign for {target}")
    ready = [
        path
        for path in root.iterdir()
        if (path / "batch.json").is_file() and any((path / "nominate" / "scopes").glob("*.yaml"))
    ]
    if not ready:
        raise SystemExit(f"chain needs a nominate top5 for {target}. Run --stage nominate first.")
    return sorted(ready)[-1]


def build_context_prompt(target: str, as_of: str) -> str:
    """The context request uses the same freeze date as both nomination prompts."""
    if not as_of:
        raise SystemExit("biological context needs a freeze date")
    ask = (ROOT / "nominate" / "prompt_context.md").read_text(encoding="utf-8")
    ask = ask.replace("<<<TARGET>>>", target).replace("<<<AS_OF>>>", as_of)
    if "<<<TARGET>>>" in ask or "<<<AS_OF>>>" in ask:
        raise SystemExit("context prompt placeholders not filled")
    return ask


def _fill_from_stored(prompt_path: Path, lists_path: Path) -> bool:
    """Reuse one stored context so a later stage reads exactly the text it checked."""
    stored = prompt_path.parent / "biological_context.md"
    if not stored.is_file():
        return False
    paragraph = stored.read_text(encoding="utf-8").strip()
    if not paragraph:
        return False
    for path in (prompt_path, lists_path):
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("<<<BIOLOGICAL_CONTEXT>>>", paragraph), encoding="utf-8")
    return True


def fill_context(batch: Path, target: str) -> None:
    """Every batch leaves the context marker for one model call to fill both prompts."""
    prompt_path = batch / "nominate" / "prompt4.md"
    lists_path = prompt_path.with_name("prompt4_lists.md")
    if "<<<BIOLOGICAL_CONTEXT>>>" not in prompt_path.read_text(encoding="utf-8"):
        return
    if _fill_from_stored(prompt_path, lists_path):
        return
    sys.path.insert(0, str(ROOT / "nominate"))
    import run_agent_plan

    meta = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    ask = build_context_prompt(target, str(meta.get("as_of") or ""))
    # This gateway emits reasoning_content even when thinking is disabled, so the
    # visible context is written only after that reasoning. The budget must leave
    # room for both; a truncated turn has finish="length" and an empty content.
    paragraph = ""
    base_ask = ask
    for _attempt in range(CONTEXT_MAX_TRIES):
        body = run_agent_plan.request_body(MODEL, ask, CONTEXT_MAX_TOKENS, False, "enabled", None)
        payload, error, _elapsed = run_agent_plan.post(body, False)
        if payload is None:
            raise SystemExit(error or "biological context failed")
        content, _reasoning, finish = run_agent_plan.message_parts(payload)
        paragraph = content.strip()
        if context_turn_ok(content, finish) and context_shape_ok(content):
            break
        ask = base_ask + CONTEXT_SHAPE_FEEDBACK
    else:
        raise SystemExit("biological context not generated or still compressed into arrow lines")
    for path in (prompt_path, lists_path):
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("<<<BIOLOGICAL_CONTEXT>>>", paragraph), encoding="utf-8")
    (prompt_path.parent / "biological_context.md").write_text(paragraph + "\n", encoding="utf-8")


def context_turn_ok(content: str, finish: str) -> bool:
    """A background turn is usable only when it finished cleanly with text."""
    return finish == "stop" and bool(content.strip())


ARROW_LINE_LIMIT = 3
CONTEXT_SHAPE_FEEDBACK = (
    "\n\nYour previous draft joined a lineage into one arrow line. Write each state "
    "on its own line as a separate item, with its target dependence and its product "
    "class on that line."
)


def context_shape_ok(content: str) -> bool:
    """Reject a background that joins a whole lineage into one arrow line.

    The prompt asks for one item per state; a lineage written as a single
    arrow-joined sentence reports every state at once, so a downstream reader
    can no longer treat a state as a branch. This is a pure shape test: it names
    no target, molecule, or lineage, and applies to every batch alike.
    """
    arrow = "\u2192"
    for line in content.splitlines():
        if line.count(arrow) >= ARROW_LINE_LIMIT or line.count("->") >= ARROW_LINE_LIMIT:
            return False
    return bool(content.strip())


def _context_pending(prompt: Path, batch: Path) -> bool:
    return prompt.resolve() == (batch / "nominate" / "prompt4.md").resolve()


def bind_nominate_prompt(batch: Path, name: str) -> Path:
    """One batch keeps the nomination prompt it started with."""
    meta_path = batch / "batch.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stored = str(meta.get("nominate_prompt") or "")
    if not stored:
        stored = name
        meta["nominate_prompt"] = stored
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    elif name not in (stored, "prompt4.md"):
        raise SystemExit(f"batch nomination prompt is {stored}")
    src = (ROOT / "nominate" / stored).resolve()
    if src.parent != (ROOT / "nominate").resolve() or not src.is_file():
        raise SystemExit(f"nomination prompt missing: {stored}")
    return src


def bind_as_of(batch: Path, typed: str) -> None:
    """One batch keeps the freeze date it started with."""
    typed = _check_date(typed)
    meta_path = batch / "batch.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stored = str(meta.get("as_of") or "")
    if typed and stored and typed != stored:
        raise SystemExit(f"batch freeze date is {stored}")
    if typed and not stored:
        meta["as_of"] = typed
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def stage_context(batch: Path, source: Path | None = None) -> None:
    """Generate the biological context only; no mechanism list and no round runs."""
    target = str(json.loads((batch / "batch.json").read_text(encoding="utf-8")).get("target") or "")
    prompt = nominate_prompt(batch, target, source)
    fill_context(batch, target)
    stored = prompt.parent / "biological_context.md"
    if not stored.is_file():
        raise SystemExit("biological context was not written")
    print(stored, flush=True)


def stage_nominate(batch: Path, run_idx: int, source: Path | None = None) -> None:
    dest = (batch / "nominate" / f"run-{run_idx}").resolve()
    dest.mkdir(parents=True, exist_ok=True)
    target = str(json.loads((batch / "batch.json").read_text(encoding="utf-8")).get("target") or "")
    prompt = nominate_prompt(batch, target, source)
    if _context_pending(prompt, batch):
        fill_context(batch, target)
    cmd = [
        PYTHON,
        "-u",
        str(ROOT / "nominate" / "run_agent_plan.py"),
        MODEL,
        "--run",
        str(run_idx),
        "--thinking",
        "enabled",
        "--prompt",
        str(prompt),
        "--out",
        str(dest),
    ]
    prior = batch / "nominate" / "round5_context.md"
    if run_idx == 5 and prior.is_file():
        cmd.extend(["--prior", str(prior)])
    _run(cmd, ROOT / "nominate")


def _nominate_one(batch: Path, run_idx: int, prompt: Path, prior: Path | None = None):
    dest = batch / "nominate" / f"run-{run_idx}"
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        PYTHON,
        "-u",
        str(ROOT / "nominate" / "run_agent_plan.py"),
        MODEL,
        "--run",
        str(run_idx),
        "--thinking",
        "enabled",
        "--prompt",
        str(prompt),
        "--out",
        str(dest),
    ]
    if prior is not None:
        cmd.extend(["--prior", str(prior)])
    log = (batch / "nominate" / f"run-{run_idx}.log").open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT / "nominate"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    finally:
        log.close()
    return proc


def _first_four_cards(batch: Path) -> dict:
    sys.path.insert(0, str(ROOT / "nominate"))
    from rounds import find_answer, parse_cards

    found = {}
    for run in range(1, 5):
        path = find_answer(batch / "nominate" / f"run-{run}", run)
        found[run] = parse_cards(path.read_text(encoding="utf-8", errors="replace"), run)
        if not found[run]:
            raise SystemExit(f"round {run} has no mechanism-card table")
    return found


def round_schedule() -> tuple[int, list[int], int]:
    """Round 1 creates the shared mechanism space before any round reads it."""
    return 1, [2, 3, 4], 5


def stage_nominate_round(batch: Path, source: Path | None = None) -> None:
    """One shared space, round 1 first, rounds 2-4 in parallel, then a gap round."""
    target = str(json.loads((batch / "batch.json").read_text(encoding="utf-8")).get("target") or "")
    prompt = nominate_prompt(batch, target, source)
    if _context_pending(prompt, batch):
        fill_context(batch, target)
    first, parallel, gap = round_schedule()
    proc = _nominate_one(batch, first, prompt)
    if proc.wait():
        raise SystemExit("nominate round 1 (shared mechanism space) failed")
    procs = [_nominate_one(batch, n, prompt) for n in parallel]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"nominate rounds {parallel} failed: {codes}")

    sys.path.insert(0, str(ROOT / "nominate"))
    from rounds import prior_context

    cards = _first_four_cards(batch)
    prior_path = batch / "nominate" / "round5_context.md"
    prior_path.write_text(prior_context(cards) + "\n", encoding="utf-8")
    proc = _nominate_one(batch, gap, prompt, prior_path)
    if proc.wait():
        raise SystemExit("nominate round 5 failed")
    stage_merge(batch)
    stage_mesh(batch)
    print(f"top5 {batch / 'nominate' / 'top5.md'}", flush=True)


def _mesh_tools():
    sys.path.insert(0, str(ROOT / "nominate"))
    import mesh_scopes

    return mesh_scopes


def _audit_tools():
    sys.path.insert(0, str(ROOT / "score"))
    from audit import run_audit

    return run_audit


def _verify_tools():
    sys.path.insert(0, str(ROOT / "nominate"))
    from verify import agents

    return agents


def stage_verify(batch: Path) -> dict:
    """Run the three checking agents on the batch's target and freeze date."""
    meta = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    target = meta.get("target") or ""
    as_of = meta.get("as_of") or ""
    if not target or not as_of:
        raise SystemExit("verify failed: batch.json needs both target and as_of")
    out = batch / "verify"
    result = _verify_tools().run(target, as_of, out)
    decisions = json.loads(Path(result["decisions"]).read_text(encoding="utf-8"))
    overrides = decisions.get("overrides") or {}
    critique = decisions.get("critique") or {}
    record = {
        "target": target,
        "as_of": as_of,
        "decisions": result["decisions"],
        "report": result["report"],
        "count_overrides": len(overrides.get("count") or []),
        "drop_overrides": len(overrides.get("drop") or []),
        "rejected": len(critique.get("reject") or []) + len(critique.get("reject_drugs") or []),
        "excluded_drugs": len((decisions.get("scope") or {}).get("exclude") or []),
    }
    (batch / "verify.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"verify {target} {as_of}: {record['excluded_drugs']} drugs excluded, "
        f"{record['count_overrides']} trials kept by ruling, "
        f"{record['rejected']} decisions rejected",
        flush=True,
    )
    return record


def stage_audit(batch: Path) -> dict:
    """Turn the batch's target and freeze date into a known-indication set."""
    meta = json.loads((batch / "batch.json").read_text(encoding="utf-8"))
    target = meta.get("target") or ""
    as_of = meta.get("as_of") or ""
    if not target or not as_of:
        raise SystemExit("audit failed: batch.json needs both target and as_of")
    decision = batch / "verify" / "decisions.json"
    # The full record stays inside the batch. Writing it to score/known/ would invent a
    # second name for a pair that already has a file there: this run's symbol is CTSC,
    # while the stored pair file is DPP1-2017-10-31.json, and the two would diverge.
    payload = _audit_tools().audit(
        target,
        as_of,
        out=batch / "known.json",
        decision_file=decision if decision.is_file() else None,
    )
    record = {
        "path": payload.get("path", ""),
        "symbol": payload.get("symbol", ""),
        "as_of": payload.get("as_of", ""),
        "audit_complete": payload.get("audit_complete", False),
        "known_count": len(payload.get("known") or []),
        "notes": payload.get("notes") or [],
    }
    (batch / "audit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"audit {record['symbol']} {record['as_of']}: "
        f"{record['known_count']} known diseases, complete={record['audit_complete']}",
        flush=True,
    )
    return payload


def stage_merge(batch: Path) -> None:
    sys.path.insert(0, str(ROOT / "nominate"))
    import merge_review

    out = merge_review.write_merge_review(batch)
    print(f"merge wrote {out}", flush=True)


def stage_exclude(batch: Path) -> None:
    sys.path.insert(0, str(ROOT / "nominate"))
    import exclude_known

    exclude_known.exclude_known_batch(batch)


def stage_mesh(batch: Path) -> None:
    payload = _mesh_tools().write_scopes(batch)
    ready = [row["name"] for row in payload["diseases"] if row.get("status") == "matched"]
    print(
        f"mesh matched {len(ready)} distinct "
        f"(skipped {len(payload.get('skipped') or [])})",
        flush=True,
    )


def library_ready(folder: Path) -> bool:
    """Both sentence libraries exist and the PubMed pass finished."""
    for name in ("target_library.json", "disease_library.json"):
        path = folder / name
        if not path.is_file():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        if not data.get("done"):
            return False
    return True


_SERVICE_STOPS = {
    "model_timeout",
    "ends_unreadable",
    "source_unavailable",
    "abstract_missing",
    "model_unavailable",
}


def _report_stands(report: Path) -> bool:
    """Keep a finished chain. A service stop is run once more, then kept."""
    if not report.is_file():
        return False
    try:
        data = json.loads(report.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    stop = str(data.get("stop") or "")
    if stop not in _SERVICE_STOPS:
        return True
    marker = report.parent / ".service_retried"
    if marker.is_file():
        return True
    marker.write_text(stop + "\n", encoding="utf-8")
    return False


def stage_chain(batch: Path) -> None:
    print(
        "warning: this stage runs chain/walk_live.py. The reporting path is "
        "chain/axis_live.py --scope <scope.yaml>, which writes axes.json. "
        "Do not put both in one table.",
        flush=True,
    )
    top5 = batch / "nominate" / "top5.json"
    if not top5.is_file():
        raise SystemExit(f"chain needs {top5}. Refusing to write into chain/top5.")
    scopes = _mesh_tools().matched_scopes(batch)
    if not scopes:
        raise SystemExit(f"chain needs a matched scope under {batch / 'nominate' / 'scopes'}. Nothing was linked.")
    import yaml

    walk = ROOT / "chain" / "walk_live.py"
    chains = (batch / "chains").resolve()
    for scope_path in scopes:
        data = yaml.safe_load(scope_path.read_text(encoding="utf-8")) or {}
        case_root = Path(str(data.get("case_root") or "")).resolve()
        if case_root != chains:
            raise SystemExit(f"{scope_path} case_root is {case_root}, not {chains}")
        mesh = str(data.get("disease_mesh") or "")
        target = str(data.get("target") or "case").lower()
        folder = chains / target / mesh
        ready = library_ready(folder)
        if not ready:
            _run([PYTHON, "-u", str(walk), "--scope", str(scope_path.resolve()), "--libraries-only"], ROOT / "chain")
        if not library_ready(folder):
            raise SystemExit(f"library unfinished, not linking: {folder}")
        for n in range(1, 6):
            report = folder / f"result-{n}" / "report.json"
            if _report_stands(report):
                print(f"skip existing {report}", flush=True)
                continue
            _run(
                [PYTHON, "-u", str(walk), "--scope", str(scope_path.resolve()), "--link-only", "--run", f"result-{n}"],
                ROOT / "chain",
            )


def stage_score(batch: Path) -> None:
    record = batch / "audit.json"
    if not record.is_file():
        stage_audit(batch)
    _run(
        [PYTHON, "-u", str(ROOT / "score" / "score_batch.py"), "--batch", str(batch.resolve())],
        ROOT / "score",
    )
    known = ""
    try:
        known = json.loads(record.read_text(encoding="utf-8")).get("path") or ""
    except (OSError, ValueError):
        known = ""
    if known and Path(known).is_file():
        _run(
            [
                PYTHON,
                "-u",
                str(ROOT / "score" / "assess.py"),
                "nominate",
                str((batch / "nominate").resolve()),
                "--known",
                known,
                "--out",
                str((batch / "score" / "nominate.json").resolve()),
            ],
            ROOT / "score",
        )


def main() -> None:
    global MODEL
    parser = argparse.ArgumentParser()
    parser.add_argument("target", nargs="?", default="", help="target name; default Kv1.3")
    parser.add_argument("--batch", default="", help="existing campaign directory")
    parser.add_argument(
        "--stage",
        choices=("context", "nominate", "merge", "exclude", "mesh", "chain", "verify", "audit", "score"),
        default="score",
    )
    parser.add_argument("--run", type=int, default=None, help="one round 1-5; omit to run all five rounds")
    parser.add_argument("--model", default="", help="nomination model; default deepseek-v4-pro")
    parser.add_argument("--as-of", default="", help="freeze date YYYY-MM-DD for this run")
    parser.add_argument(
        "--prompt",
        default="prompt4.md",
        help="nomination prompt in nominate/; a batch keeps its first choice",
    )
    args = parser.parse_args()
    if args.model:
        MODEL = args.model
    if not args.target and not args.batch and args.stage in {"context", "nominate", "chain"}:
        args.target = "Kv1.3"
    if args.batch:
        batch = resolve_batch(args.batch)
        if not (batch / "batch.json").is_file():
            raise SystemExit(f"not a batch: {batch}")
        if not args.model:
            MODEL = resume_model(batch, MODEL)
    elif args.stage == "chain":
        if not args.target:
            raise SystemExit("pass a target name or --batch <campaign>")
        batch = latest_ready_batch(args.target)
        print(batch, flush=True)
    else:
        if not args.target:
            raise SystemExit("pass a target name or --batch <campaign>")
        batch = open_batch(args.target, args.as_of)
        print(batch, flush=True)
    bind_as_of(batch, args.as_of)
    if args.stage == "context":
        source = bind_nominate_prompt(batch, args.prompt)
        stage_context(batch, source)
    elif args.stage == "nominate":
        source = bind_nominate_prompt(batch, args.prompt)
        if args.run is None:
            stage_nominate_round(batch, source)
        else:
            stage_nominate(batch, args.run, source)
    elif args.stage == "merge":
        stage_merge(batch)
    elif args.stage == "exclude":
        stage_exclude(batch)
    elif args.stage == "mesh":
        stage_mesh(batch)
    elif args.stage == "chain":
        stage_chain(batch)
    elif args.stage == "verify":
        stage_verify(batch)
    elif args.stage == "audit":
        stage_audit(batch)
    else:
        stage_score(batch)


def _self_check() -> None:
    import tempfile

    first, parallel, gap = round_schedule()
    assert first == 1 and first not in parallel and parallel == [2, 3, 4] and gap == 5
    with tempfile.TemporaryDirectory() as tmp:
        batch = Path(tmp)
        (batch / "batch.json").write_text(
            json.dumps({"model": "gateway-x"}) + "\n", encoding="utf-8"
        )
        assert resume_model(batch, "deepseek-v4-pro") == "gateway-x"
        (batch / "batch.json").write_text(json.dumps({}) + "\n", encoding="utf-8")
        assert resume_model(batch, "deepseek-v4-pro") == "deepseek-v4-pro"
        assert resume_model(batch / "absent", "deepseek-v4-pro") == "deepseek-v4-pro"
        assert resolve_batch("campaigns/some-batch").is_absolute()
        assert resolve_batch(".").is_absolute()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "disease_library.json").write_text(
            json.dumps({"done": True, "sentences": []}) + "\n", encoding="utf-8"
        )
        (folder / "target_library.json").write_text(
            json.dumps({"done": False, "sentences": []}) + "\n", encoding="utf-8"
        )
        assert not library_ready(folder)
        (folder / "target_library.json").write_text(
            json.dumps({"done": True, "sentences": []}) + "\n", encoding="utf-8"
        )
        assert library_ready(folder)
        timeout = folder / "result-1"
        timeout.mkdir()
        report = timeout / "report.json"
        report.write_text(json.dumps({"stop": "model_timeout", "steps": []}) + "\n", encoding="utf-8")
        assert not _report_stands(report)
        assert _report_stands(report)
        report.write_text(json.dumps({"stop": "attempt_limit", "steps": []}) + "\n", encoding="utf-8")
        assert _report_stands(report)
    with tempfile.TemporaryDirectory() as tmp:
        batch = Path(tmp)
        (batch / "batch.json").write_text(
            json.dumps({"target": "KCNA3", "as_of": "2026-04-30"}) + "\n", encoding="utf-8"
        )
        kept = nominate_prompt(batch, "KCNA3")
        kept_text = kept.read_text(encoding="utf-8")
        assert kept == batch / "nominate" / "prompt4.md"
        assert "2026-04-30" in kept_text and "<<<AS_OF>>>" not in kept_text
        assert "KCNA3" in kept_text and "<<<BIOLOGICAL_CONTEXT>>>" in kept_text
        assert kept.with_name("prompt4_lists.md").read_text(encoding="utf-8").count("<<<BIOLOGICAL_CONTEXT>>>") >= 1
        assert "<<<ROUND_INSTRUCTIONS>>>" in kept_text
        (batch / "batch.json").write_text(
            json.dumps({"target": "PCSK9", "as_of": "2018-06-01"}) + "\n", encoding="utf-8"
        )
        swapped = nominate_prompt(batch, "PCSK9")
        judge = swapped.read_text(encoding="utf-8")
        lists = swapped.with_name("prompt4_lists.md").read_text(encoding="utf-8")
        assert swapped == batch / "nominate" / "prompt4.md"
        assert "2018-06-01" in judge and "Kv1.3" not in judge
        assert "<<<CLOSED_LISTS>>>" in judge and "<<<AS_OF>>>" not in judge
        assert "<<<BIOLOGICAL_CONTEXT>>>" in judge
        assert "<<<ROUND_INSTRUCTIONS>>>" in judge and "<<<PRIOR_CARDS>>>" in judge
        assert "PCSK9" in lists and "2018-06-01" in lists and "Kv1.3" not in lists
        assert "<<<BIOLOGICAL_CONTEXT>>>" in lists
        source = (ROOT / "nominate" / "prompt4.md").read_text(encoding="utf-8")
        assert "<<<AS_OF>>>" in source and "<<<BIOLOGICAL_CONTEXT>>>" in source
        assert bind_nominate_prompt(batch, "prompt4.md") == ROOT / "nominate" / "prompt4.md"
        # A stored context is reused so a later stage reads exactly what was checked.
        assert not _fill_from_stored(kept, kept.with_name("prompt4_lists.md"))
        (batch / "nominate" / "biological_context.md").write_text(
            "stored context\n", encoding="utf-8"
        )
        assert _fill_from_stored(kept, kept.with_name("prompt4_lists.md"))
        assert "<<<BIOLOGICAL_CONTEXT>>>" not in kept.read_text(encoding="utf-8")
        assert "stored context" in kept.with_name("prompt4_lists.md").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        batch = Path(tmp)
        (batch / "batch.json").write_text(
            json.dumps({"target": "PCSK9", "as_of": "2018-06-01"}) + "\n", encoding="utf-8"
        )
        swapped = nominate_prompt(batch, "PCSK9")
        text = swapped.read_text(encoding="utf-8")
        assert swapped == batch / "nominate" / "prompt4.md"
        assert "separate audit" in text
        assert "2018-06-01" in text and "Kv1.3" not in text
        assert _context_pending(swapped, batch)
    with tempfile.TemporaryDirectory() as tmp:
        batch = Path(tmp)
        (batch / "batch.json").write_text(
            json.dumps({"target": "CTSC", "as_of": "2017-10-31"}) + "\n", encoding="utf-8"
        )
        calls = {}

        class FakeAudit:
            @staticmethod
            def audit(target: str, as_of: str, out=None, decision_file=None) -> dict:
                calls["args"] = (target, as_of)
                calls["decision"] = str(decision_file or "")
                calls["out"] = str(out or "")
                return {
                    "path": str(out or (batch / "known.json")),
                    "symbol": "CTSC",
                    "as_of": as_of,
                    "audit_complete": True,
                    "known": [{"name": "Bronchiectasis"}],
                    "notes": [],
                }

        class FakeVerify:
            @staticmethod
            def run(target: str, as_of: str, out: Path) -> dict:
                calls["verify"] = (target, as_of)
                out.mkdir(parents=True, exist_ok=True)
                decisions = out / "decisions.json"
                decisions.write_text(
                    json.dumps(
                        {
                            "scope": {"exclude": [{"name": "Broad", "reason": "family blocker"}]},
                            "overrides": {"count": [{"nct": "NCT1"}], "drop": []},
                            "critique": {"reject": [{"nct": "NCT2"}], "reject_drugs": []},
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                return {"decisions": str(decisions), "report": str(out / "report.md")}

        original = _audit_tools
        original_verify = _verify_tools
        globals()["_audit_tools"] = lambda: FakeAudit
        globals()["_verify_tools"] = lambda: FakeVerify
        try:
            record = stage_verify(batch)
            assert calls["verify"] == ("CTSC", "2017-10-31")
            assert record["count_overrides"] == 1 and record["rejected"] == 1
            assert json.loads((batch / "verify.json").read_text(encoding="utf-8"))["excluded_drugs"] == 1
            payload = stage_audit(batch)
        finally:
            globals()["_audit_tools"] = original
            globals()["_verify_tools"] = original_verify
        assert calls["args"] == ("CTSC", "2017-10-31")
        # The record stays in the batch: score/known/ already holds a differently named
        # file for this pair, and a second name for one pair is a bug.
        assert calls["out"] == str(batch / "known.json"), calls["out"]
        assert Path(calls["out"]).parent == batch
        # The audit applies the decisions the verify stage wrote, when they exist.
        assert calls["decision"].endswith("verify\\decisions.json") or calls["decision"].endswith("verify/decisions.json")
        assert payload["symbol"] == "CTSC"
        record = json.loads((batch / "audit.json").read_text(encoding="utf-8"))
        assert record["known_count"] == 1 and record["audit_complete"] is True
        assert record["as_of"] == "2017-10-31"
        # The audit is never run against a guessed date.
        (batch / "batch.json").write_text(json.dumps({"target": "CTSC"}) + "\n", encoding="utf-8")
        try:
            stage_audit(batch)
            raise AssertionError("a batch without as_of must be refused")
        except SystemExit:
            pass
    # The context request must carry the batch freeze date, not a guessed one.
    ask = build_context_prompt("PCSK9", "2018-06-01")
    assert "PCSK9" in ask and "2018-06-01" in ask
    assert "<<<TARGET>>>" not in ask and "<<<AS_OF>>>" not in ask
    assert "Use only information available before" in ask
    try:
        build_context_prompt("PCSK9", "")
        raise AssertionError("context prompt needs a freeze date")
    except SystemExit:
        pass
    # A truncated background turn (finish="length", empty content) must be
    # retried; a clean stop with text is accepted. The budget covers the long
    # reasoning trace this gateway emits before the visible paragraph.
    assert context_turn_ok("a context paragraph", "stop")
    assert not context_turn_ok("a context paragraph", "length")
    assert not context_turn_ok("   ", "stop")
    assert not context_turn_ok("", "length")
    assert not context_shape_ok("B lineage. naive \u2192 activated \u2192 memory \u2192 plasma cell")
    assert not context_shape_ok("B lineage. a -> b -> c -> d")
    assert context_shape_ok("B lineage.\n- naive\n- activated\n- memory\n- plasma cell")
    assert context_shape_ok("dependence rises \u2192 terminal state")
    assert not context_shape_ok("   ")
    assert "own line" in CONTEXT_SHAPE_FEEDBACK
    assert CONTEXT_MAX_TOKENS >= 64000 and CONTEXT_MAX_TRIES >= 2
    print("self_check ok")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--self-check":
        _self_check()
    else:
        main()
