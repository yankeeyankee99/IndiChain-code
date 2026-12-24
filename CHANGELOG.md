# Changelog

## v1.2.1 - MeSH comma-inversion and official entry-term matching in known-indication filtering

### Nomination and scoring (`score/assess.py`, `nominate/exclude_known.py`, `tests/test_known_matching.py`)
- Fixed MeSH comma-inverted descriptor matching (`"Head, Qualifier"` -> `"Qualifier Head"`, e.g. `Hemoglobinuria, Paroxysmal` [`D006457`], `Dermatitis, Atopic` [`D003876`], `Arthritis, Rheumatoid` [`D001172`], `Colitis, Ulcerative` [`D003093`], `Pulmonary Disease, Chronic Obstructive` [`D029424`]), official MeSH entry-term and synonym resolution via `chain/resources/official_ontology.json` and NLM entry terms, possessive normalization, and British/American medical spelling normalization in `score/assess.py` (`known_names()` and `is_known()`), shared by both `nominate/exclude_known.py` and `score/bench_percent.py`.
- Added offline regression suite `tests/test_known_matching.py` and expanded `score/assess.py` `self-check`.

## v1.2.0 - unified DAG mechanism-chain engine and organ-compartment barriers

Code release reproducing all 27 retrospective nomination campaigns, all 22
recovered retrospective mechanism-chain runs, and the prospective `Kv1.3–IgAN`
mechanism-chain exploration reported in the manuscript.

### Mechanism chain (`chain/dag_live.py`, `chain/engine/`)
- Added the unified shared-evidence directed acyclic graph (DAG) mechanism-chain
  builder (`chain/dag_live.py`, `chain/engine/dag.py`, `chain/engine/retriever.py`,
  `chain/engine/gates.py`, `chain/engine/ontology.py`, `chain/engine/llm_client.py`,
  `chain/engine/render.py`) alongside `chain/resources/official_ontology.json`.
- Deterministic verification against official PubMed and Europe PMC abstract
  records enforces unique bibliographic resolution, contiguous verbatim passage
  matching, and strict pre-cutoff publication date compliance (`100.0%` pre-cutoff
  compliance and `99.2%` mean verbatim matching across the seven audited pairs).
- Dual-mode proposal grounding switch: `--mode benchmark` (default, restricting
  opening node proposals strictly to entities attested in pre-cutoff opening
  sentences for retrospective benchmark evaluation) and `--mode discovery`
  (allowing cross-compartment mechanistic bridge proposals subject to identical
  verbatim abstract verification for prospective unapproved targets).
- Target-agnostic MeSH organ-compartment barriers (including CNS brain-parenchyma
  filtering for non-neural diseases), non-oncology tumour/cancer-cell-line
  context stripping, generic high-frequency glue-term demotion, and multi-branch
  disease-pathology landmark termination ensuring every assembled chain closes at
  the prespecified MeSH disease descriptor.
- Added comprehensive offline regression suites under `tests/test_dag_engine.py`,
  `tests/test_v33_*.py`, and `tests/test_v34_*.py`.

### Nomination and scoring (`nominate/`, `score/`, `run.py`)
- Retained unchanged from `v1.1.2` (stratified five-round frontier nomination,
  semantic consolidation, audited known-indication exclusion, and three-metric
  evaluation scorer `score/bench_percent.py`).

## v1.1.2 - drop-routing fix

The version that produced the run records deposited in the run-archive record.
`v1.1.1` differs from it in `chain/axis_live.py` and its regression test only.

### Mechanism chain
- `chain/axis_live.py`: a group returned with `role="drop"` is now applied
  before the id-consistency branch. A drop of many heterogeneous writings
  (their MeSH/UniProt identifiers necessarily conflict) previously entered the
  conflict branch and was inverted into "keep as independent nodes", the
  opposite of what the reply asked for. A drop needs no id consistency: a drop
  of a hundred different terms is still a drop. Found on the PCSK9 re-run.
- `chain/axis_live.py`: the drop instruction now separates a disease's core
  clinical consequences and downstream pathology (kept) from unrelated
  complications (dropped), as a second drop line beside the target-side one;
  the category list reads "unrelated complications".
- `chain/test_componentA2.py`: added `test_drop_group_survives_id_conflict`
  (drop group with conflicting ids must be removed, not kept) and extended
  `test_drop_line_has_no_benchmark_names` to the new drop line and to the
  disease-side ban list.

## v1.1.1 - Zenodo archiving release

No change to the pipeline. Adds `CITATION.cff` and `.zenodo.json` so that the
archived record carries the manuscript's author list, licence, keywords and
description instead of the repository defaults, and adds a `## Citation` section
to the README. This is the version deposited in Zenodo and cited in the
manuscript's code availability statement; `v1.1.0` is the same code without these
two metadata files.

## v1.1.0 - manuscript release

Code snapshot corresponding to the IndiChain manuscript. Supersedes
v1.0.0, which predates the stratified frontier nomination and the
audited known-set exclusion.

### Nomination
- Frequency-of-mention consensus replaced by **stratified frontier
  nomination**: one closed candidate table per structure, then five rounds -
  R1 target-proximal cell state, R2 molecular and intercellular effector,
  R3 tissue output, R4 organ-system consequence, R5 residual coverage pass.
- Added `nominate/rounds.py` (round schedule), `nominate/merge_review.py`
  (single semantic merge: group, rename, select five), and
  `nominate/exclude_known.py`. Exclusion reads the audited known set written
  by `score/audit/run_audit.py`, so nomination and scoring share one
  definition of "known"; it runs after selection and does not backfill.
- Removed `batch_top5.py`, `merge_counts.py`, `nominate/prompt4_prior.md`.

### Mechanism chain
- `chain/axis_live.py` extended (+326 lines vs v1.0.0): component-A endpoint
  identity with role-based drop, same-side synonym consolidation,
  cross-side deduplication, and source-manifest anchoring.
- Added offline unit tests `chain/test_componentA2.py`,
  `chain/test_componentA3.py`.

### Scoring / audit
- `score/audit/`: ClinicalTrials.gov retrieval, judge, and audit updates;
  `score/known/*.json` known sets refreshed for the manuscript targets.

### Not in this repository
- Per-drug audit traces (`score/known/_audit/`), run intermediates
  (`runs/`, `campaigns/`), and cached HTTP responses. See the manuscript
  data availability statement.
