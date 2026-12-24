"""Clean Markdown & self-contained HTML report renderers with objective bibliographic provenance badges (v3.0)."""
from __future__ import annotations

import html


def _counts(sentences: list[dict]) -> dict[str, int]:
    c = {"related": 0, "co-occurrence": 0, "denied": 0}
    for s in sentences:
        r = str(s.get("relation") or "")
        if r in c:
            c[r] += 1
    return c


_SUB_REL_LABELS = {
    "causal_promotes": ("related · 正向促进 (+)", "tag-promotes"),
    "causal_inhibits": ("related · 负向抑制 (-)", "tag-inhibits"),
    "associative": ("related · 伴随相关 (~)", "tag-assoc"),
    "study_objective": ("co-occurrence · 研究设问", "tag-co-occurrence"),
}


def _relation_display(row: dict) -> tuple[str, str]:
    rel = str(row.get("relation") or "")
    sub = str(row.get("sub_relation") or "")
    if sub in _SUB_REL_LABELS:
        return _SUB_REL_LABELS[sub]
    return rel, f"tag-{rel}"


def _provenance_parts(row: dict) -> list[str]:
    parts: list[str] = []
    pt = str(row.get("pub_type") or "").strip()
    sl = str(row.get("study_level") or "").strip()
    jn = str(row.get("journal") or "").strip()
    dt = str(row.get("date") or "").strip()
    yr = dt[:4] if len(dt) >= 4 and dt[:4].isdigit() else ""
    if pt:
        parts.append(pt)
    if sl:
        parts.append(sl)
    if jn:
        parts.append(f"{jn} {yr}".strip())
    return parts


def _tier_badge_md(tier: str) -> str:
    if tier == "consensus_core":
        return " `[Consensus Core / 保底共识主干]`"
    if tier == "anchored_exploratory":
        return " `[Anchored Exploratory / 两端锚定探索支链]`"
    return ""


def _tier_badge_html(tier: str) -> str:
    if tier == "consensus_core":
        return '<span class="tier tier-core">Consensus Core · 保底共识主干</span>'
    if tier == "anchored_exploratory":
        return '<span class="tier tier-exp">Anchored Exploratory · 两端锚定探索支链</span>'
    return ""


_CONFIDENCE_LABELS = {
    "HIGH_CONSENSUS": "高可信度 · 多跳因果一致且具备人体证据支撑 (HIGH_CONSENSUS)",
    "MODERATE_PRECLINICAL": "中等可信度 · 因果闭环但主要依赖动物/细胞模型外推 (MODERATE_PRECLINICAL)",
    "CAUTION_CONTESTED": "审慎警示 · 关键跳存在反方否定争议或因果薄弱缺口 (CAUTION_CONTESTED)",
    "INSUFFICIENT": "证据不足 · 未形成干净的端到端严格方向因果链 (INSUFFICIENT)",
}

_NET_POL_LABELS = {
    "net_promotes (+)": "净正向致病驱动 (+) [适宜抑制/阻断]",
    "net_inhibits (-)": "净负向保护/抑制 (-) [适宜激动，抑制需防反向加重]",
    "undetermined (~)": "净方向待定 (~) [含伴随相关/仅共现或争议跳]",
}


def render_markdown_report(
    target: str,
    disease: str,
    axes: list[dict],
    status_note: str,
    incomplete: list[dict] | None = None,
    *,
    mode: str = "benchmark",
    risk_scorecard: dict | None = None,
) -> str:
    mode_label = (
        "Strict Benchmark (100% Pre-Cutoff Sentence-Grounded Proposals)"
        if mode == "benchmark"
        else "Prospective Discovery (Literature-Verified Hypothesis Exploration)"
    )
    lines = [f"# {target} → {disease}", "", f"> **Mode**: `{mode}` — {mode_label}", ""]
    if risk_scorecard:
        conf_raw = str(risk_scorecard.get("confidence_tier") or "")
        conf_lbl = _CONFIDENCE_LABELS.get(conf_raw, conf_raw)
        lines.extend([
            "## 随车证据可信度与风险体检卡 (Evidence & Risk Scorecard)",
            "",
            "| 体检维度 | 统计结果 |",
            "| :--- | :--- |",
            f"| **综合证据等级** | **{conf_lbl}** |",
            f"| 闭环链总数 / 全跳无争议严格因果链 | `{risk_scorecard.get('total_chains', 0)}` 条 / **`{risk_scorecard.get('clean_strict_causal_chains', 0)}` 条** |",
            f"| 整链净因果方向分布 | 正向致病驱动(+): `{risk_scorecard.get('net_promotes_chains', 0)}` 条 · 负向保护/抑制(-): `{risk_scorecard.get('net_inhibits_chains', 0)}` 条 |",
            f"| 人体临床/样本证据覆盖链数 | `{risk_scorecard.get('human_backed_chains', 0)} / {risk_scorecard.get('total_chains', 0)}` 条 |",
            f"| 风险警示跳统计 | 正反争议跳(Contested): `{risk_scorecard.get('contested_hops_total', 0)}` · 仅共现缺口跳: `{risk_scorecard.get('co_only_hops_total', 0)}` · 仅伴随相关跳: `{risk_scorecard.get('assoc_only_hops_total', 0)}` |",
            "",
        ])
    lines.extend(["## Summary", "", status_note.strip(), ""])
    for idx, ax in enumerate(axes, 1):
        hops = ax.get("hops") or []
        if not hops:
            continue
        tier = str(ax.get("tier") or "")
        chain_title = " → ".join([hops[0]["left"], *[h["right"] for h in hops]])
        net_pol = str(ax.get("net_polarity") or "")
        pol_badge = f" `[{_NET_POL_LABELS.get(net_pol, net_pol)}]`" if net_pol else ""
        lvl_parts = []
        if ax.get("highest_study_level"):
            lvl_parts.append(f"最高证据: {ax['highest_study_level']}")
        if ax.get("human_hop_ratio"):
            lvl_parts.append(f"人体支撑跳: {ax['human_hop_ratio']}")
        lvl_badge = f" `[{' · '.join(lvl_parts)}]`" if lvl_parts else ""
        lines.extend([f"## {idx}. {chain_title}{_tier_badge_md(tier)}{pol_badge}{lvl_badge}", ""])
        for h in hops:
            c = _counts(h.get("sentences") or [])
            contested = bool(h.get("contested") or (c["related"] > 0 and c["denied"] > 0))
            contest_md = " `[存在条件依赖/争议 Contested]`" if contested else ""
            lines.extend([
                f"### {h['left']} → {h['right']}{contest_md}",
                "",
                f"related {c['related']}, denied {c['denied']}, co-occurrence {c['co-occurrence']}",
                "",
            ])
            for row in h.get("sentences") or []:
                cite = f"PMID:{row['pmid']}" if row.get("pmid") else (f"DOI:{row['doi']}" if row.get("doi") else "")
                dt = row.get("date") or ""
                prov = _provenance_parts(row)
                prov_str = f" [{' · '.join(prov)}]" if prov else ""
                rel_lbl, _ = _relation_display(row)
                lines.append(f"- [{rel_lbl}]{prov_str} {row.get('sentence', '')} ({cite}, {dt})")
            lines.append("")
    if incomplete:
        lines.extend(["## Pruned / Incomplete Branches", ""])
        for item in incomplete[:30]:
            path_str = " → ".join(item.get("nodes") or [])
            lines.append(f"- {path_str}: {item.get('stop', '')}")
        lines.append("")
    return "\n".join(lines)


def render_html_report(
    target: str,
    disease: str,
    axes: list[dict],
    status_note: str,
    sentence_count: dict,
    llm_stats: dict,
    *,
    mode: str = "benchmark",
    risk_scorecard: dict | None = None,
) -> str:
    esc = html.escape
    risk_html = ""
    if risk_scorecard:
        conf_raw = str(risk_scorecard.get("confidence_tier") or "")
        conf_lbl = _CONFIDENCE_LABELS.get(conf_raw, conf_raw)
        risk_html = (
            f'<div class="meta"><b>随车风险体检卡</b>: {esc(conf_lbl)} · '
            f'严格因果链: <b>{risk_scorecard.get("clean_strict_causal_chains", 0)}/{risk_scorecard.get("total_chains", 0)}</b> '
            f'(+:{risk_scorecard.get("net_promotes_chains", 0)} / -:{risk_scorecard.get("net_inhibits_chains", 0)}) · '
            f'人体覆盖链: <b>{risk_scorecard.get("human_backed_chains", 0)}</b> · '
            f'争议跳: <b>{risk_scorecard.get("contested_hops_total", 0)}</b> · 仅共现跳: <b>{risk_scorecard.get("co_only_hops_total", 0)}</b></div>'
        )
    cards = []
    for idx, ax in enumerate(axes, 1):
        hops = ax.get("hops") or []
        if not hops:
            continue
        tier = str(ax.get("tier") or "")
        title = " → ".join([hops[0]["left"], *[h["right"] for h in hops]])
        hop_blocks = []
        for h in hops:
            c = _counts(h.get("sentences") or [])
            contested = bool(h.get("contested") or (c["related"] > 0 and c["denied"] > 0))
            contest_html = ' <span class="contest">存在条件依赖/争议 Contested</span>' if contested else ""
            badge_cls = "rel" if c["related"] > 0 else "co"
            s_items = []
            for row in h.get("sentences") or []:
                rel_lbl, tag_cls = _relation_display(row)
                pmid = str(row.get("pmid") or "")
                doi = str(row.get("doi") or "")
                link = (
                    f'<a href="https://pubmed.ncbi.nlm.nih.gov/{esc(pmid)}/" target="_blank">PMID:{esc(pmid)}</a>'
                    if pmid else (f'<span>DOI:{esc(doi)}</span>' if doi else "")
                )
                prov = _provenance_parts(row)
                prov_html = f'<span class="prov">{esc(" · ".join(prov))}</span> ' if prov else ""
                s_items.append(
                    f'<li><span class="tag {esc(tag_cls)}">{esc(rel_lbl)}</span>{prov_html}{esc(str(row.get("sentence") or ""))} '
                    f'<small>({link} · {esc(str(row.get("date") or ""))})</small></li>'
                )
            hop_blocks.append(
                f'<div class="hop"><div class="hop-head hop-{badge_cls}">'
                f'<strong>{esc(h["left"])} → {esc(h["right"])}{contest_html}</strong> '
                f'<span>related: {c["related"]} | co-occurrence: {c["co-occurrence"]} | denied: {c["denied"]}</span>'
                f'</div><ul>{"".join(s_items)}</ul></div>'
            )
        cards.append(
            f'<section class="card"><h2>{idx}. {esc(title)} {_tier_badge_html(tier)}</h2>{"".join(hop_blocks)}</section>'
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{esc(target)} → {esc(disease)} | IndiChain DAG v3.0</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1080px;margin:2rem auto;padding:0 1rem;color:#1e293b;line-height:1.55;background:#f8fafc}}
h1{{color:#0f172a;border-bottom:2px solid #cbd5e1;padding-bottom:.5rem}}
h2{{font-size:1.12rem;display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-top:0}}
.meta{{background:#e2e8f0;padding:.75rem 1rem;border-radius:8px;font-size:.9rem;margin-bottom:1.25rem}}
.summary{{background:#fff;border-left:4px solid #0284c7;padding:1rem 1.25rem;border-radius:6px;box-shadow:0 1px 2px rgba(0,0,0,.05);white-space:pre-wrap}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:1.25rem;margin-top:1.25rem;box-shadow:0 1px 3px rgba(0,0,0,.04)}}
.hop{{margin-top:.85rem;border-top:1px dashed #e2e8f0;padding-top:.75rem}}
.hop-head{{display:flex;justify-content:space-between;font-size:.95rem}}
.hop-rel strong{{color:#0f766e}} .hop-co strong{{color:#b45309}}
.tag{{display:inline-block;padding:1px 7px;border-radius:4px;font-size:.76rem;font-weight:600;margin-right:5px}}
.tag-related,.tag-promotes{{background:#ccfbf1;color:#115e59}} .tag-inhibits{{background:#fae8ff;color:#86198f}} .tag-assoc{{background:#e0f2fe;color:#075985}} .tag-co-occurrence{{background:#fef3c7;color:#92400e}} .tag-denied{{background:#fee2e2;color:#991b1b}}
.contest{{display:inline-block;padding:1px 7px;border-radius:4px;font-size:.73rem;font-weight:600;background:#fff7ed;color:#c2410c;border:1px solid #fdba74;margin-left:6px}}
.prov{{display:inline-block;padding:1px 7px;border-radius:4px;font-size:.74rem;background:#eef2ff;color:#3730a3;border:1px solid #c7d2fe;margin-right:6px}}
.tier{{display:inline-block;padding:2px 9px;border-radius:999px;font-size:.76rem;font-weight:600}}
.tier-core{{background:#dcfce7;color:#166534;border:1px solid #86efac}}
.tier-exp{{background:#f0f9ff;color:#0369a1;border:1px solid #7dd3fc}}
small{{color:#64748b}}
</style></head><body>
<h1>{esc(target)} → {esc(disease)}</h1>
    <div class="meta">Mode: <b>{esc(mode)}</b> · Complete chains: <b>{len(axes)}</b> · Distinct verified sentences: <b>{sentence_count.get("distinct", 0)}</b> · Model: <b>{esc(str(llm_stats.get("model", "")))}</b> ({llm_stats.get("calls", 0)} batched calls)</div>
{risk_html}
<div class="summary">{esc(status_note)}</div>
{"".join(cards)}
</body></html>"""
