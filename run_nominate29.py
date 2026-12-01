#!/usr/bin/env python3
"""Batch driver: 29 frozen known pairs + the Kv1.3 forward case.

All nominate calls go through the dedicated TokenHub gateway. The chain line
keeps Bohrium, so the two runs never compete for one gateway quota.
"""
from __future__ import annotations
import json, re, subprocess, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path("/root/indichain-1130")
CFG = ROOT / "pairs_nominate_29.json"
LOGDIR = ROOT / "runs" / "nominate29"
LOGDIR.mkdir(parents=True, exist_ok=True)
STATE = LOGDIR / "state.json"
MODEL = "deepseek-v4-pro-0813"
WORKERS = 5

data = json.loads(CFG.read_text(encoding="utf-8"))
pairs = [dict(p) for p in data["pairs"]]
pairs.append(dict(slug="kv13-igan", target="Kv1.3", disease="IgA nephropathy",
                  mesh="D005922", as_of="2026-04-30",
                  aliases=["iga nephropathy", "igan", "iga glomerulonephritis",
                           "glomerulonephritis, iga", "berger disease"],
                  source="forward/Kv1.3", stage="nominate", forward=True))
if "--only" in sys.argv:
    keep = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    pairs = [p for p in pairs if p["slug"] in keep]

existing = {}
if STATE.is_file():
    try:
        existing = json.loads(STATE.read_text(encoding="utf-8")).get("results", {})
    except Exception:
        existing = {}

def done_before(p) -> bool:
    r = existing.get(p["slug"])
    if not r or r.get("rc") != 0:
        return False
    b = r.get("batch") or ""
    return bool(b and (Path(b) / "nominate" / "top5.md").is_file())

def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

def batch_from_log(log: Path) -> str:
    try:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.startswith("/root/indichain-1130/campaigns/"):
                return line
    except Exception:
        pass
    return ""

def read_top5(batch: str) -> list[str]:
    p = Path(batch) / "nominate" / "top5.md"
    if not p.is_file():
        return []
    return [l.strip() for l in p.read_text(encoding="utf-8", errors="replace").splitlines()
            if re.match(r"^\d+\.", l.strip())]

def hit_of(p, batch):
    """Conservative nomination hit: exact MeSH id or target name/alias in top5."""
    if not batch:
        return {"hit": None, "why": "no batch path"}
    lines = read_top5(batch)
    if not lines:
        return {"hit": None, "why": "no top5.md", "top5": []}
    text = " ".join(lines)
    low = norm(text)
    mesh = (p.get("mesh") or "").strip()
    matched = []
    for n in [p["disease"]] + list(p.get("aliases") or []):
        n2 = norm(n)
        if n2 and n2 in low:
            matched.append(n)
    if mesh and re.search(re.escape(mesh), text, re.I):
        matched.append("MeSH:" + mesh)
    return {"hit": bool(matched), "matched": sorted(set(matched)), "top5": lines}

def run_one(p):
    slug = p["slug"]
    log = LOGDIR / (slug + ".log")
    t0 = time.time()
    rec = {"slug": slug, "target": p["target"], "as_of": p["as_of"],
           "disease": p["disease"], "mesh": p.get("mesh") or "",
           "source": p.get("source"), "forward": bool(p.get("forward")),
           "started": datetime.now().isoformat(timespec="seconds")}
    cmd = [sys.executable, "-u", "run.py", p["target"], "--as-of", p["as_of"],
           "--stage", "nominate", "--model", MODEL]
    with log.open("w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
    rec["rc"] = proc.returncode
    rec["elapsed_s"] = round(time.time() - t0, 1)
    rec["batch"] = batch_from_log(log)
    rec["hit"] = hit_of(p, rec["batch"])
    return rec

def main():
    queue = deque(p for p in pairs if not done_before(p))
    skipped = [p["slug"] for p in pairs if done_before(p)]
    state = {"version": data["version"], "gateway": "tokenhub.tencentmaas.com",
             "model": MODEL, "driver_started": datetime.now().isoformat(timespec="seconds"),
             "total": len(pairs), "skipped_resumed": skipped,
             "pending": [p["slug"] for p in queue], "results": dict(existing)}
    def save():
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save()
    print("driver: %d to run, %d resumed, workers=%d" % (len(queue), len(skipped), WORKERS), flush=True)
    running = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        while queue or running:
            while queue and len(running) < WORKERS:
                p = queue.popleft()
                running[ex.submit(run_one, p)] = p
                state["pending"] = [q["slug"] for q in queue]
                save()
                time.sleep(2.0)  # stagger: same-target pairs must not collide on one batch dir
            finished = [f for f in list(running) if f.done()]
            for f in finished:
                p = running.pop(f)
                try:
                    rec = f.result()
                except Exception as e:
                    rec = {"slug": p["slug"], "rc": -99, "error": str(e), "hit": {"hit": None}}
                state["results"][p["slug"]] = rec
                save()
                h = (rec.get("hit") or {}).get("hit")
                print("[%s] %-16s rc=%-3s hit=%-5s %ss" % (
                    datetime.now().strftime("%H:%M:%S"), p["slug"], rec.get("rc"),
                    str(h), rec.get("elapsed_s")), flush=True)
            if not finished:
                time.sleep(5)
    state["driver_finished"] = datetime.now().isoformat(timespec="seconds")
    state["pending"] = []
    save()
    ok = sum(1 for r in state["results"].values() if r.get("rc") == 0)
    hits = sum(1 for r in state["results"].values()
               if not r.get("forward") and (r.get("hit") or {}).get("hit") is True)
    print("ALL DONE: %d/%d rc=0, known-pair hits=%d" % (ok, len(pairs), hits), flush=True)

if __name__ == "__main__":
    main()
