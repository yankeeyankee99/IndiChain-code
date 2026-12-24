#!/usr/bin/env python3
"""从一次真实链产出生成金标准重放断言文件 gold-replay.json。

用法：python chain/make_gold_from_run.py runs/pcsk9-hc-gold-1216

读 run 目录里的：
  - gold-retrieval.json  采集的 query -> papers 冻结检索世界（canonical_ends 唯一网络依赖）
  - ends.json            最终端点（含 verify，记录每个 keep/rename 的 accepted tier）
  - judged-target.json / judged-disease.json   真实 judged 候选
  - target-writings.json / lexicon.json        anchor 写法

产出 run 目录下的 gold-replay.json：
  {
    "pair": {"target":..., "mesh":..., "anchor_target": [...], "anchor_disease": [...]},
    "retrieval": { query: [paper_payload, ...] },        # 冻结检索世界
    "candidates": {"target": [...], "disease": [...]},   # judged 候选
    "asserts": [ {"side","name","tier","expect"} ... ]   # 纯函数锁定的判决
  }

锁定边界（为什么这样分）：
  canonical_ends 四层写法源里，只有 shape 层（verbatim 自证 + 字符串改写）是纯函数，
  不依赖 LLM/Bohrium；mesh/literature/model 层分别依赖 MeSH 图 / Bohrium 召回 / LLM，
  都不可冻结。因此 gold 只把「shape 层 accepted 的端点」锁成硬断言：给定冻结检索，
  这些端点必须 keep/rename 且逐字节一致。model 层命中的端点（如 LDL receptor
  degradation）本质是 LLM 随机，不进硬锁，只作为「已知 LLM 层覆盖」记录，避免误报警。
"""
import json
import sys
from pathlib import Path


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def build_asserts(ends: dict, side: str) -> list[dict]:
    """只锁 shape 层 accepted 的端点（确定性）。其余 tier 记录但不断言。"""
    out = []
    for e in ends.get(side, []):
        v = e.get("verify") or {}
        name = e.get("name") or ""
        accepted_tier = None
        for t in v.get("tried") or []:
            if t.get("reason") == "accepted":
                accepted_tier = t.get("tier")
                break
        out.append({
            "side": side,
            "name": name,
            "original": v.get("original") or name,
            "decision": v.get("decision"),
            "accepted_tier": accepted_tier,
            # shape 层 accepted 才可确定性重放
            "deterministic": accepted_tier == "shape",
        })
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: make_gold_from_run.py <run_dir>")
        return 2
    run_dir = Path(sys.argv[1])

    needed = ["gold-retrieval.json", "ends.json", "judged-target.json",
              "judged-disease.json", "target-writings.json", "lexicon.json"]
    for f in needed:
        if not (run_dir / f).is_file():
            print(f"缺少 {f}: {run_dir}")
            return 2

    # 冻结检索世界
    raw = load_json(run_dir / "gold-retrieval.json")
    retrieval = {}
    for entry in raw.get("queries", []):
        q = entry["query"]
        retrieval.setdefault(q, [])
        for pl in entry["papers"]:
            if pl not in retrieval[q]:
                retrieval[q].append(pl)

    ends = load_json(run_dir / "ends.json")
    judged_t = load_json(run_dir / "judged-target.json")
    judged_d = load_json(run_dir / "judged-disease.json")
    tw = load_json(run_dir / "target-writings.json")
    lx = load_json(run_dir / "lexicon.json")

    gold = {
        "pair": {
            "target": "PCSK9",
            "mesh": "D006937",
            "anchor_target": tw,
            "anchor_disease": lx,
        },
        "retrieval": retrieval,
        "candidates": {
            "target": judged_t.get("end") or [],
            "disease": judged_d.get("end") or [],
        },
        "asserts": {
            "target": build_asserts(ends, "target"),
            "disease": build_asserts(ends, "disease"),
        },
    }

    out = run_dir / "gold-replay.json"
    out.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")

    n_q = len(retrieval)
    n_p = sum(len(v) for v in retrieval.values())
    n_det = sum(1 for s in gold["asserts"].values() for a in s if a["deterministic"])
    n_model = sum(1 for s in gold["asserts"].values() for a in s if a["accepted_tier"] == "model")
    print(f"写出 {out}")
    print(f"冻结查询 {n_q} 条，共 {n_p} 篇文献")
    print(f"确定性断言(shape 层) {n_det} 条；LLM 层(model) {n_model} 条(不锁)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
