# IndiChain

IndiChain nominates indications for a specified molecular target and keeps each mechanistic step inspectable. A freeze date limits literature retrieval and clinical-trial lookup. Nomination derives one shared mechanism space (actions, processes, and products), divided by structural branch, then runs five rounds that read the same lists from different starting points: target-dependent cell state, molecular and intercellular process, cell functions and tissue outputs, tissue and organ consequence, and one gap round that reads the first four. Released molecules, cell-state changes, and structural or functional tissue outputs are equally eligible in every round. One semantic consolidation groups the cards and selects five indications. An optional exclusion step then drops indications already known for the target, using an audited known set built from the target and freeze date alone. Mechanism search stores literature sentences and labels each step supported or co-occurrence.

## Run

Set `ARK_API_KEY` for model calls. Mechanism search also needs `BOHRIUM_API_KEY` for Bohrium paper search. Put them in the environment or in a `.env` file. Do not commit that file.

```text
python run.py --target Kv1.3 --as-of 2026-04-30
python chain/axis_live.py --target Kv1.3 --mesh D005922 --out out --as-of 2026-04-30
```

Nomination prompts are `nominate/prompt4_lists.md`, `nominate/prompt4.md`, and `nominate/prompt_context.md`. The five rounds and their card format are in `nominate/rounds.py`. The procedure note is `workflow.md`.

## Scores

`score/bench_percent.py` computes the three percentages reported in the manuscript: absent from the known set, verbatim in the cited abstract, and published on or before the freeze date.

`score/assess.py` and `scoring.md` compute a separate weighted indication-assessment score. That score is not the three percentages in the manuscript.

## Layout

- `run.py` runs one campaign batch.
- `nominate/` writes the closed lists, five nominations, and the top five.
- `nominate/verify/` checks the target's old-indication set with three agents.
- `chain/axis_live.py` builds and labels a mechanism chain.
- `score/audit/` rebuilds a known set from the target and the freeze date alone.
- `score/` reads stored outputs.

## Citation

Citation metadata is in `CITATION.cff` (GitHub shows it under "Cite this
repository"). Each archived release carries its own DOI; the concept DOI covers
all versions.

```text
Yan, K., Yang, M., Pang, L., Li, D., Cao, Y., Wei, Z., Wang, D. & Guo, W.
IndiChain: a target-first framework for therapeutic indication exploration
through mechanistic evidence chains (v1.1.1). Zenodo.
https://doi.org/10.5281/zenodo.24831018
```

Concept DOI (all versions): https://doi.org/10.5281/zenodo.24831017

The per-pair run archives, campaign records and scoring output are deposited in a
separate Zenodo record, cited in the manuscript's data availability statement.

## Releases

See `CHANGELOG.md`. The current manuscript snapshot is tag `v1.1.1`, which is the
release deposited in Zenodo. `v1.1.0` is the same pipeline code without the
citation metadata files.
