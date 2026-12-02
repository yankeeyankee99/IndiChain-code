#!/usr/bin/env python3
"""Rerun 3 miss pairs + run 3 missing bench pairs, all on the Aliyun gateway.

Forced rerun: the 3 miss pairs (il17a-hs/il4r-bp/c5-mg) already have a top5.md
and would be skipped by the main driver's done_before(); this driver does not
read the old state, so every pair runs fresh. A separate state file keeps the
main nominate29 results untouched.
"""
from __future__ import annotations
import json, re, subprocess, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path("/root/indichain-1130")
LOGDIR = ROOT / "runs" / "bench6"
LOGDIR.mkdir(parents=True, exist_ok=True)
STATE = LOGDIR / "state.json"
MODEL = "deepseek-v4-pro-0813"
WORKERS = 5

# 3 miss (forced rerun) + 3 missing bench pairs
PAIRS = [
    dict(slug="il17a-hs", target="IL17A", disease="Hidradenitis Suppurativa",
         mesh="D017497", as_of="2015-04-13",
         aliases=["hidradenitis suppurativa", "hs", "acne inversa"],
         source="known-pairs/nominate", stage="nominate"),
    dict(slug="il4r-bp", target="IL4R", disease="Pemphigoid, Bullous",
         mesh="D010391", as_of="2020-10-28",
         aliases=["bullous pemphigoid", "pemphigoid, bullous", "bp"],
         source="known-pairs/nominate", stage="nominate"),
    dict(slug="c5-mg", target="C5", disease="Myasthenia Gravis",
         mesh="D009157", as_of="2008-10-01",
         aliases=["myasthenia gravis", "mg"],
         source="known-pairs/nominate", stage="nominate"),
    dict(slug="c5-nmosd", target="C5", disease="Neuromyelitis Optica",
         mesh="D009471", as_of="2009-04-01",
         aliases=["neuromyelitis optica", "nmo", "neuromyelitis optica spectrum disorder",
                  "nmosd", "devic disease"],
         source="known-pairs/nominate", stage="nominate"),
    dict(slug="cd19-igg4rd", target="CD19", disease="Immunoglobulin G4-Related Disease",
         mesh="D000077733", as_of="2016-03-01",
         aliases=["igg4-related disease", "igg4 related disease", "igg4-rd", "igg4rd",
                  "igg4-related sclerosing disease"],
         source="known-pairs/nominate", stage="nominate"),
    dict(slug="il5-copd", target="IL5", disease="Pulmonary Disease, Chronic Obstructive",
         mesh="D029424", as_of="2012-01-01",
         aliases=["copd", "chronic obstructive pulmonary disease",
                  "pulmonary disease, chronic obstructive", "emphysema", "chronic bronchitis"],
         source="known-pairs/nominate", stage="nominate"),
]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def batch_from_log(log: Path) -> str:
    try:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line.startswith(str(ROOT / "campaigns") + "/"):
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
           "source": p.get("source"), "started": datetime.now().isoformat(timespec="seconds")}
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
    state = {"version": "bench6-rerun", "gateway": "aliyun",
             "model": MODEL, "driver_started": datetime.now().isoformat(timespec="seconds"),
             "total": len(PAIRS), "pending": [p["slug"] for p in PAIRS], "results": {}}

    def save():
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save()
    print("driver: %d to run, workers=%d" % (len(PAIRS), WORKERS), flush=True)
    queue = deque(PAIRS)
    running = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        while queue or running:
            while queue and len(running) < WORKERS:
                p = queue.popleft()
                running[ex.submit(run_one, p)] = p
                state["pending"] = [q["slug"] for q in queue]
                save()
                time.sleep(2.0)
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
    hits = sum(1 for r in state["results"].values() if (r.get("hit") or {}).get("hit") is True)
    print("ALL DONE: %d/%d hit" % (hits, len(PAIRS)), flush=True)


if __name__ == "__main__":
    main()
