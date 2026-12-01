"""Find the drugs developed against one target.

Two public sources are combined, because neither alone is complete:

- Open Targets `drugAndClinicalCandidates` lists clinical-stage drugs whose
  mechanism is this target. It is curated and includes discontinued programmes.
- ChEMBL `mechanism` lists compounds with a recorded mechanism of action. It
  sometimes reaches a compound that Open Targets does not attach to the target.

A local seed file adds compounds a reader knows about and the two sources miss.
Each drug keeps the name of the source that supplied it, so a thin result is
visible in the audit file instead of looking like a clean empty set.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GQL = "https://api.platform.opentargets.org/api/v4/graphql"
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
HERE = Path(__file__).resolve().parent
SEEDS = HERE / "seeds.json"

TARGET_QUERY = """
{ target(ensemblId: "%s") { approvedSymbol approvedName
    proteinIds { id source }
    drugAndClinicalCandidates { count
      rows { maxClinicalStage drug { id name synonyms { label } } } } } }
"""

# A pair is named the way the field names it, not always by gene symbol.
ALIASES = {
    "IL-23 P19": "IL23A",
    "IL-23": "IL23A",
    "IL23 P19": "IL23A",
    "IL-23A": "IL23A",
    "DPP1": "CTSC",
    "KV1.3": "KCNA3",
    "KV1.3 CHANNEL": "KCNA3",
    # Open Targets does not answer a search for the hyphenated receptor name.
    "IGF-1R": "IGF1R",
    "IGF 1R": "IGF1R",
    "IGF1-R": "IGF1R",
}

# A salt or a solvate is the same molecule. Open Targets lists each form as its own
# drug, so without this the audit searches the same name twice and reports two rows.
FORM_WORDS = {
    "PROPANEDIOL", "ANHYDROUS", "CITRATE", "PIDOLATE", "SODIUM", "POTASSIUM",
    "CALCIUM", "HYDROCHLORIDE", "MESYLATE", "TOSYLATE", "SUCCINATE", "FUMARATE",
    "TARTRATE", "BESYLATE", "PHOSPHATE", "SULFATE", "ACETATE", "MALEATE",
    "DIHYDRATE", "MONOHYDRATE", "HYDRATE", "SOLVATE",
}

# A drug keeps the most advanced stage any of its forms reached.
STAGE_RANK = {
    "APPROVAL": 8, "PREAPPROVAL": 7, "PHASE_4": 6, "PHASE_3": 5,
    "PHASE_2": 4, "PHASE_1_2": 3, "PHASE_1": 2, "WITHDRAWAL": 1, "": 0,
}


def base_name(name: str) -> str:
    """The molecule, with a trailing salt or solvate word removed."""
    words = (name or "").split()
    while len(words) > 1 and words[-1].upper() in FORM_WORDS:
        words.pop()
    return " ".join(words) or (name or "").strip()

SEARCH_QUERY = """
{ search(queryString: "%s", entityNames: ["target"]) { hits { id name } } }
"""


def _post(query: str, timeout: int = 60, attempts: int = 5) -> dict:
    body = json.dumps({"query": query}).encode("utf-8")
    last = None
    for _ in range(attempts):
        request = urllib.request.Request(
            GQL, data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(1.5)
            continue
        if payload.get("errors"):
            raise RuntimeError(payload["errors"][0].get("message", "graphql error"))
        return payload.get("data") or {}
    raise RuntimeError(f"open targets unavailable: {last}") from last


def _get(url: str, timeout: int = 45) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def candidates(name: str) -> list[str]:
    """Every spelling worth trying, most literal first."""
    text = (name or "").strip()
    out = [text]
    inner = ""
    if "(" in text and text.endswith(")"):
        outer, inner = text[:-1].split("(", 1)
        out.extend([outer.strip(), inner.strip()])
    for part in list(out):
        alias = ALIASES.get(part.upper())
        if alias:
            out.append(alias)
    seen = []
    for part in out:
        if part and part not in seen:
            seen.append(part)
    return seen


def resolve_target(name: str, post=_post) -> dict:
    """Map a symbol, an alias, or an Ensembl id to the Ensembl id Open Targets uses."""
    text = (name or "").strip()
    if not text:
        raise ValueError("empty target name")
    if text.upper().startswith("ENSG"):
        return {"ensembl": text.upper(), "symbol": "", "matched": "ensembl", "query_used": text}
    tried = []
    for term in candidates(text):
        data = post(SEARCH_QUERY % _escape(term))
        hits = ((data.get("search") or {}).get("hits") or [])
        exact = [h for h in hits if (h.get("name") or "").upper() == term.upper()]
        chosen = exact[0] if exact else (hits[0] if hits else None)
        tried.append(term)
        if not chosen:
            continue
        return {
            "ensembl": chosen["id"],
            "symbol": chosen.get("name") or "",
            "matched": "symbol" if exact else "closest",
            "query_used": term,
            "tried": tried,
        }
    raise RuntimeError(f"no Open Targets target matches {text!r}; tried {tried}")


def target_profile(ensembl: str, post=_post) -> dict:
    data = post(TARGET_QUERY % ensembl)
    target = data.get("target") or {}
    if not target:
        raise RuntimeError(f"no Open Targets target for {ensembl}")
    uniprot = ""
    for row in target.get("proteinIds") or []:
        if row.get("source") == "uniprot_swissprot":
            uniprot = row.get("id") or ""
            break
    rows = ((target.get("drugAndClinicalCandidates") or {}).get("rows")) or []
    drugs = []
    for row in rows:
        drug = row.get("drug") or {}
        if not drug.get("name"):
            continue
        drugs.append(
            {
                "name": drug["name"],
                "id": drug.get("id") or "",
                "aliases": [
                    row["label"]
                    for row in drug.get("synonyms") or []
                    if row.get("label") and row["label"].strip().lower() != drug["name"].strip().lower()
                ],
                "stage": row.get("maxClinicalStage") or "",
                "source": "opentargets",
            }
        )
    return {
        "ensembl": ensembl,
        "symbol": target.get("approvedSymbol") or "",
        "approved_name": target.get("approvedName") or "",
        "uniprot": uniprot,
        "drugs": drugs,
        "drug_count_reported": (target.get("drugAndClinicalCandidates") or {}).get("count"),
    }


def _get_retry(get, url: str, attempts: int = 3, timeout: int = 60) -> dict:
    last = None
    for _ in range(attempts):
        try:
            return get(url, timeout=timeout) if get is _get else get(url)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            time.sleep(1.0)
    raise last  # type: ignore[misc]


def chembl_drugs(uniprot: str, get=_get, names: dict | None = None) -> list[dict]:
    """Mechanism rows for this protein, then the preferred name of each molecule.

    `names` maps a ChEMBL id already named by another source to that name, so the
    molecule endpoint is only called for an id that has no name yet.
    """
    names = names or {}
    if not uniprot:
        return []
    found = []
    targets = _get_retry(get, f"{CHEMBL}/target.json?target_components__accession={urllib.parse.quote(uniprot)}&limit=5")
    for target in targets.get("targets") or []:
        target_id = target.get("target_chembl_id")
        if not target_id:
            continue
        mechanisms = _get_retry(get, f"{CHEMBL}/mechanism.json?target_chembl_id={target_id}&limit=1000")
        for row in mechanisms.get("mechanisms") or []:
            molecule = row.get("molecule_chembl_id")
            if not molecule:
                continue
            name = names.get(molecule, "")
            if not name:
                try:
                    detail = _get_retry(get, f"{CHEMBL}/molecule/{molecule}.json")
                    name = detail.get("pref_name") or ""
                except (urllib.error.URLError, TimeoutError, RuntimeError):
                    name = ""
            found.append(
                {
                    "name": name or molecule,
                    "id": molecule,
                    "stage": row.get("max_phase"),
                    "mechanism": row.get("mechanism_of_action") or "",
                    "source": "chembl",
                }
            )
    return found


def parse_block(block) -> dict:
    """Normalise one target's `include`/`exclude` block, from a file or an agent.

    An agent writes the same shape as `seeds.json`, so one parser covers both and
    a decision made by hand and a decision made by the verify stage cannot drift
    apart.
    """
    if isinstance(block, list):
        block = {"include": block}
    include = []
    for row in (block or {}).get("include") or []:
        if isinstance(row, str):
            row = {"name": row}
        if row.get("name"):
            include.append(
                {
                    "name": row["name"],
                    "aliases": [a for a in (row.get("aliases") or []) if a],
                    "source": "seed",
                }
            )
    exclude = []
    for row in (block or {}).get("exclude") or []:
        if isinstance(row, str):
            row = {"name": row}
        if row.get("name"):
            exclude.append({"name": row["name"], "reason": row.get("reason") or ""})
    return {"include": include, "exclude": exclude}


def seed_drugs(symbol: str, path: Path | None = None) -> dict:
    """Local additions and exclusions for one target.

    A seed file may list drugs the databases miss, and may exclude a drug with a
    written reason. An exclusion is a data decision with its reason stored next
    to it, not a rule hidden in code.
    """
    path = path or SEEDS
    if not path.is_file():
        return {"include": [], "exclude": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return parse_block(payload.get(symbol.upper()) or {})


def _drop_excluded(drugs: list[dict], exclude: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove an excluded drug by name and return what was removed with its reason."""
    removed = []
    kept = []
    for drug in drugs:
        hit = next(
            (row for row in exclude if row["name"].strip().lower() == drug["name"].strip().lower()),
            None,
        )
        if hit:
            removed.append({"name": drug["name"], "reason": hit["reason"]})
            continue
        kept.append(drug)
    return kept, removed


def merge(drugs: list[dict]) -> list[dict]:
    """One row per molecule. A salt form and its parent are the same drug.

    The name and every spelling of it stay together as aliases, so a trial that
    writes `GEFAPIXANT CITRATE` is still matched to `GEFAPIXANT`.
    """
    seen = {}
    order = []
    for row in drugs:
        raw = (row.get("name") or "").strip()
        key = base_name(raw).lower()
        if not key:
            continue
        if key not in seen:
            seen[key] = {
                "name": base_name(raw),
                "aliases": [],
                "ids": [],
                "sources": [],
                "stage": row.get("stage"),
            }
            order.append(key)
        entry = seen[key]
        for alias in [raw] + list(row.get("aliases") or []):
            if alias and alias.lower() != entry["name"].lower() and alias not in entry["aliases"]:
                entry["aliases"].append(alias)
        if row.get("id"):
            entry["ids"].append(row["id"])
        if row.get("source") and row["source"] not in entry["sources"]:
            entry["sources"].append(row["source"])
        old = str(entry.get("stage") or "")
        new = str(row.get("stage") or "")
        if STAGE_RANK.get(new, 0) > STAGE_RANK.get(old, 0):
            entry["stage"] = new
    return [seen[key] for key in order]


def target_drugs(
    name: str, post=_post, get=_get, seeds: Path | None = None, seed_patch: dict | None = None
) -> dict:
    resolved = resolve_target(name, post=post)
    profile = target_profile(resolved["ensembl"], post=post)
    named = {row["id"]: row["name"] for row in profile["drugs"] if row.get("id")}
    chembl = []
    chembl_error = ""
    try:
        chembl = chembl_drugs(profile["uniprot"], get=get, names=named)
    except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError) as exc:
        chembl_error = f"{type(exc).__name__}: {exc}"
    local = seed_drugs(profile["symbol"] or resolved["symbol"], path=seeds)
    if seed_patch:
        extra = parse_block(seed_patch)
        local = {
            "include": local["include"] + extra["include"],
            "exclude": local["exclude"] + extra["exclude"],
        }
    drugs, dropped = _drop_excluded(
        merge(profile["drugs"] + chembl + local["include"]), local["exclude"]
    )
    return {
        "target": name,
        "ensembl": resolved["ensembl"],
        "symbol": profile["symbol"] or resolved["symbol"],
        "approved_name": profile["approved_name"],
        "uniprot": profile["uniprot"],
        "matched": resolved.get("matched"),
        "query_used": resolved.get("query_used", ""),
        "drugs": drugs,
        "excluded_drugs": dropped,
        "sources": {
            "opentargets": len(profile["drugs"]),
            "chembl": len(chembl),
            "seed": len(local["include"]),
            "excluded": len(dropped),
            "chembl_error": chembl_error,
        },
    }
