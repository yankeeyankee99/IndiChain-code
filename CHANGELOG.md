# Changelog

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
