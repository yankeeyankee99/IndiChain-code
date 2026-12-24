# IndiChain

IndiChain nominates indications for a specified molecular target and keeps each mechanistic step inspectable. A freeze date limits literature retrieval and clinical-trial lookup. Nomination derives one shared mechanism space (actions, processes, and products), divided by structural branch, then runs five rounds that read the same lists from different starting points: target-dependent cell state, molecular and intercellular process, cell functions and tissue outputs, tissue and organ consequence, and one gap round that reads the first four. Released molecules, cell-state changes, and structural or functional tissue outputs are equally eligible in every round. One semantic consolidation groups the cards and selects five indications. An optional exclusion step then drops indications already known for the target, using an audited known set built from the target and freeze date alone. Mechanism search builds multi-branch directed acyclic evidence chains verified verbatim against official PubMed and Europe PMC abstracts on or before the freeze date, labelling each step as `related`, `co-occurrence`, or `denied`.

## Run

Set `ARK_API_KEY` (or compatible OpenAI-protocol model gateway variables) for model calls, `BOHRIUM_API_KEY` for Bohrium paper retrieval, and optionally `NCBI_API_KEY` for higher-throughput PubMed E-utilities lookup. Put them in the environment or in a `.env` file. Do not commit that file.

```text
# Stage 1: Target-first indication nomination
python run.py --target Kv1.3 --as-of 2026-04-30

# Stage 2: Stepwise mechanism-chain construction
#   --mode benchmark  (default: strict opening-sentence-grounded retrospective mode)
#   --mode discovery  (prospective exploration mode for unapproved targets)
python chain/dag_live.py --target CFB --mesh D005922 --as-of 2018-02-07 --mode benchmark --out out/cfb-igan
python chain/dag_live.py --target Kv1.3 --mesh D005922 --as-of 2026-04-30 --mode discovery --out out/kv13-igan
```

Nomination prompts are `nominate/prompt4_lists.md`, `nominate/prompt4.md`, and `nominate/prompt_context.md`. The five rounds and their card format are in `nominate/rounds.py`. The procedure note is `workflow.md`.

## Scores & Tests

`score/bench_percent.py` computes the three percentages reported in the manuscript: absent from the known set, verbatim in the cited abstract, and published on or before the freeze date.

`score/assess.py` and `scoring.md` compute a separate weighted indication-assessment score. That score is not the three percentages in the manuscript.

Run the offline deterministic unit-test suites across nomination, chain construction, and scoring with:

```text
pytest tests nominate score
```

## Layout

- `run.py` runs a nomination campaign batch (`run_nominate29.py` / `run_bench6.py` run benchmark batches).
- `nominate/` generates the closed biological lists, five stratified rounds, semantic consolidation, and known-indication exclusion.
- `nominate/verify/` checks the target's known-indication set with three verification agents.
- `chain/dag_live.py` and `chain/engine/` build, verify, and render multi-branch mechanism-chain DAGs (`chain/axis_live.py` retains legacy entry compatibility).
- `chain/resources/official_ontology.json` provides MeSH / UniProt / GO ontology lookups and organ-compartment barriers.
- `score/audit/` rebuilds an audited known-indication set from ClinicalTrials.gov using the target and freeze date alone.
- `score/` evaluates stored nomination and chain outputs without modifying them.
- `tests/` contains offline deterministic unit and regression test suites.

## Citation

Citation metadata is in `CITATION.cff` (GitHub shows it under "Cite this repository"). Each archived release carries its own version DOI; the concept DOI resolves to the latest version.

```text
Yan, K., Yang, M., Pang, L., Zhu, R., Li, D., Cao, Y., Wei, Z., Wang, D. & Guo, W.
IndiChain: a target-first framework for therapeutic indication exploration
through mechanistic evidence chains (v1.2.1). Zenodo.
https://doi.org/10.5281/zenodo.24831017
```

Concept DOI (all versions): https://doi.org/10.5281/zenodo.24831017

The per-pair run archives, campaign records, and scoring output are deposited in a separate Zenodo record (`https://doi.org/10.5281/zenodo.24912824`), cited in the manuscript's Data availability statement.

## Releases

See `CHANGELOG.md`. Tag `v1.2.1` is the unified release reproducing all nomination and mechanism-chain results in the manuscript.
