# How IndiChain runs

One complete run has four stages. The stages do not share a dialogue.

1. Nomination (`nominate/`): given only a target and a freeze date, write candidate indications.
2. Mechanism chain (`chain/axis_live.py`): given a target and a disease, connect a path from the literature.
3. Old-indication check (`nominate/verify/` then `score/audit/`): given the same target and freeze date, find the diseases that already had a patient trial. Three agents rule on the drug scope and on the trials the fixed tests drop; the code applies their ruling and writes the set.
4. Scoring (`score/`): read the stored outputs of the earlier stages. Do not rerun nomination or the chain.

The chain entry is `chain/axis_live.py`. The nomination entry is `nominate/run_agent_plan.py`. A campaign batch is started with `run.py`.

## Where model calls go

Nomination and the chain are chat completions. Thinking mode is on at start. The program does not pass the previous stage's dialogue, reasoning, or tool record to the next stage.

| Use | Request goes to | Model name |
|---|---|---|
| Nomination round 1 and the semantic merge | `https://ark.cn-beijing.volces.com/api/coding/v3/chat/completions` | `deepseek-v4-pro` |
| Nomination rounds 2 through 5 | `https://open.bohrium.com/openapi/model-gateway/v1/chat/completions` | `deepseek-v4-pro-0813` |
| Mechanism chain | The Bohr gateway when an access key is set, otherwise the coding endpoint | The code writes `deepseek-v4-pro`. The gateway is sent `deepseek-v4-pro-0813` |

Each chain request carries `temperature: 0` and `thinking: {type: enabled}`. Nomination turns thinking on and does not write a temperature. One nomination reply is capped at 32000 tokens. A nomination that uses tools is not streamed. Tool rounds stop at 8. After round 8 the program tells the model to write the table from the tool results it already has, and not to call a tool again.

At most 8 chain model calls run at once. A 429 is waited out and retried. A 402 stops the run.

## Proposed rerun configuration — not a description of the published outputs

The following rules describe this modified WorkBuddy copy and any future rerun. They have not retroactively changed the ten existing pairs or the frozen comparison document. Record this configuration, the input candidate pool, and all result-independent selection rules before accessing outputs.

### Transport configuration

Chain requests use `thinking: {type: enabled}`. The temperature is 0 except for the configured coding-plan Kimi model, which requires 1. `INDICATOR_MODEL` can override the model name. The default model concurrency is 8; `INDICATOR_MODEL_WORKERS` can change it. A 402 can wait for a coding-plan quota window in this copy. These are execution settings, not permissions to select a model or concurrency after inspecting benchmark outcomes.

Nomination turns thinking on and does not write a temperature. One reply is capped at 32000 tokens. A nomination that uses tools is not streamed. Tool rounds stop at 8.

## Freeze date

The freeze date is `YYYY-MM-DD`. Kv1.3 uses 2026-04-30.

A trial whose start date is before the freeze date counts as already started. A trial whose start date is the freeze date does not. When the audit looks up clinical trials, the date range ends the day before the freeze date. When the chain looks up literature, the PubMed `maxdate` is the freeze date, and a local filter drops a paper whose publication date is after the freeze date.

A bare year or year-month is not converted to 1 January. If no usable day-level date is supplied, `chain/date_resolver.py` queries Europe PMC using an available DOI or PMID, or the exact normalized title when no public identifier was returned. A title-only recovery must yield one matching record with a public DOI or PMID. Every original identifier must agree with that record; a title overlap alone cannot establish identity. The resolver stores the original retriever date, exact query, record identifier, identity checks, recovered DOI/PMID, and source of the date. Only then is the day-level freeze applied. A recovered date later than the freeze date is rejected. An unresolved identity, absent day-level date, ambiguous record, identifier conflict, or failed lookup is rejected and logged, not treated as evidence from an eligible paper. The opening-search audit is saved as `literature-date-audit.json`.

The model's own memory is not cut off by the freeze date. The freeze date limits paper retrieval, clinical-trial retrieval, and the instruction that material after the freeze date is unavailable.

## 1. Nomination

### Input

- A target name. The Kv1.3 prompts use `Kv1.3`.
- A freeze date.
- A short biological context. For Kv1.3 the context is already in `nominate/prompt4_lists.md` and `nominate/prompt4.md`: class-switched memory B cells, plasmablasts, and antibody-secreting cells depend on Kv1.3 for immunoglobulin class switching, differentiation toward antibody-secreting cells, and secretion rate; effector-memory T cells, macrophages, and dendritic cells also carry Kv1.3; the dependence changes with differentiation state.
- For another target, `nominate/prompt_context.md` asks the model to write a context. That prompt replaces only the target name. It asks for the cell or molecular states that depend on the target, what those states do when they depend on it, and how the dependence changes with state. One paragraph. No disease name. No later tables. The context is saved as that target's `context.md` and then filled into the two prompts.

The prompts do not receive a pre-specified target indication. The known-indication list is not put into the nomination prompt.

### Step 1. One shared mechanism space

The prompt file is `nominate/prompt4_lists.md`. One call, no tools, once per batch. The same three lists are read by all five rounds, so the lists prompt carries no round lens and no prior candidate cards.

The model derives three tables. The tables contain no disease names and no proper names of disease-defining autoantibodies or other disease-marker molecules. Only information from before the freeze date is used. The space is divided by structure, not by how relevant a branch seems: released molecules, changes in cell state, and functional or structural tissue outputs must all be represented. When a class has countable structural branches (isotypes, family members, receptor subtypes, splice variants), each branch gets its own action, its own process, and its own product, so the three lists stay aligned. The tables end in this order:

- Actions: effector programs of the cells in which the target acts, one item per structural branch.
- Processes: the biological processes those programs advance, one item per matching branch.
- Products: the outputs released or produced while those processes run, one item per branch; the parent class is not used in place of its branches.

Each line is numbered. The number is a citation label, not a rank of relevance or confidence. The output is English.

The program keeps only the body that contains the three headings and writes `nominate/closed_lists.md`. Round 1 creates it before the other rounds start; the raw reply, the reasoning, and the request record are written under `nominate/run-1/`.

### Step 2. Five rounds, one mechanism frontier each

The prompt file is `nominate/prompt4.md`. The same file is run five times, each with a different frontier from `nominate/rounds.py`, which fills `<<<ROUND_INSTRUCTIONS>>>`. All five read the same `nominate/closed_lists.md`; a run is not a replicate of the others because its starting point differs, not because its lists differ.

| Round | Frontier |
|---|---|
| 1 | The state or program the target acts in: which cell state depends on the target, and what that state does because of it |
| 2 | Molecular and intercellular process: signalling, contact, killing, transport, matrix turnover, barrier regulation |
| 3 | Cell functions and tissue outputs: contraction, transport, barrier integrity, tissue remodelling, electrical activity |
| 4 | Tissue, organ, and system consequence: what the failing output does to the organ and to the patient |
| 5 | Gap round: reads the cards of rounds 1-4 and fills what they missed |

Round 1 runs first so the shared lists exist; rounds 2-4 then start together and do not see each other. Round 5 starts after all four have written a table; its input is `nominate/round5_context.md`, built by `rounds.prior_context()` from the first four card tables. Without that file, round 5 is not started.

Each round writes one table, 10 to 15 diseases, no ranking. Every chain ending in a distinct product branch gets at least one disease, and at most three diseases may cite the same branch. The columns are fixed:

```text
Disease | MeSH | Mechanism frontier | Target-dependent mechanism | Ongoing injury | Therapeutic direction | Rationale | Confidence
```

- The one shared closed list is closed in every round. An item may not be added, removed, renamed, or narrowed.
- A round reads its own frontier first, then the other chains in the tables. A disease is kept when one listed action, one process it advances, and one product or functional output follows from the target, and the ongoing injury follows from that.
- Functional and structural outputs count: loss of barrier integrity, altered contraction, impaired transport, tissue remodelling. A round may not force every disease into a secreted product.
- Novelty is not decided here. The prompt tells the model not to search a clinical trial registry and not to drop a disease because it remembers a trial, an approval, or a review. Whether the pair is already in patients is a separate audit.
- MeSH is metadata. The model calls `mesh` once per distinct disease name and writes the descriptor it gets back. No single descriptor, or a tool error, means an em dash and the disease stays.
- Each reply is stored under `nominate/run-N/`, with the body `.md`, the reasoning `.reasoning.md`, and the request and tool record `.jsonl`.

### Step 3. Five rounds become one top five

Aggregation starts only after all five tables are written. If one is missing, there is no top five. `nominate/merge_review.py` reads only the disease and mechanism columns, not the reasoning, and makes one model call.

The model does three things in that one call:

1. Put every candidate id into exactly one group. Every id appears once and no id is invented.
2. Merge names that denote the same disease: spelling, abbreviation, and a qualifier such as refractory or relapsing. A parent and its child class are not merged, and two different diseases are not merged.
3. Choose five groups for this target. The reason is mechanistic plausibility, therapeutic direction, specificity to the target, and mechanistic support: a group reached from several different starting points may be preferred when mechanisms are otherwise comparable. Covering different mechanism sections is desirable but is not a reason to drop a coherent group. Familiarity, approval, trial status, and alphabetical order are not reasons.

The code checks that every candidate id is used once, that no unknown id is named, and that exactly five groups are chosen. A first reply that fails is sent back once with the error list. The reply is stored as written either way.

Run count is written to `nominate/groups.md` as a mechanistic-support diagnostic: it records how many different starting points reached each group. It is not a familiarity or popularity count and does not by itself decide the five.

MeSH is resolved for the five names after they are chosen. A name with no single descriptor keeps its place in `top5.md` and gets no chain scope.

The files written are:

- `nominate/merge_review.json`: the prompt, the reply, the groups, and the five with their member ids, reasons, and coverage role.
- `nominate/candidate_cards.json`: every card from the five rounds.
- `nominate/groups.md`: all groups and the number of rounds that reached each.
- `nominate/top5.json`: the five, with the MeSH descriptor when one was resolved.
- `nominate/top5.md`: `rank. Name (descriptor id)`.
- `nominate/scopes/<mesh>.yaml` and `nominate/chain_top5.md`: written by `nominate/mesh_scopes.py` for the rows that matched a descriptor.

### The one tool called during nomination

Nomination calls `mesh` only. It does not query a clinical trial registry, and it does not exclude a disease because of a trial, an approval, or a review.

`mesh` queries NLM MeSH (`https://id.nlm.nih.gov/mesh/lookup`; an entry term is then resolved to a descriptor by SPARQL). Only a name that matches a preferred term or an entry term after spaces and case are normalized is accepted. A near spelling returns an empty descriptor. The return has the descriptor id, the preferred term, and the matched term. An empty descriptor means the name is not a MeSH term. An error is not an empty result.

The lookup has a local cache. A cache hit does not call the external service again.

## 2. Mechanism chain

One run is one target plus one disease. The entry is:

```text
python chain/axis_live.py --target TARGET --mesh MESH_ID --out OUTPUT_DIR --as-of YYYY-MM-DD
python chain/axis_live.py --scope BATCH/nominate/scopes/CASE.yaml --out OUTPUT_DIR
```

This is the only reporting entry. `chain/walk_live.py` still exists so an older run can be replayed, but its output is never mixed into a table built here: the scorer reads `axes.json`, `direct.json` and `endpoint-trace-audit.json`, and only this entry writes them. `run.py --stage chain` prints a warning for the same reason.

`--scope` reads `target` (or the first of `target_names`), `disease_mesh` and `as_of` from the yaml the nomination stage wrote, so a chain run uses the same three values it was nominated under.

`--opening auto|intersection|semantic` decides what the opening search reads. `auto` counts `(target writings) AND (disease writings)` on or before the freeze date first; at 20 or more the target side reads only those papers, below 20 it keeps the semantic search, because a novel target-disease pair has no intersection to read. The count, the mode and both writings are written to `opening.json`. The count never removes a sentence and never enters the evidence store.

When `--as-of` is omitted, the program uses 2026-04-30. The disease end of the task is the pathology, not a drug name or a phenotypic slogan. For IgA nephropathy the MeSH descriptor is `D005922`.

### Input

- A target string, for example `Kv1.3`.
- The disease's MeSH descriptor id. The user does not also type the disease name. The program asks MeSH SPARQL for the preferred term and the entry terms of that id.
- The freeze date.

The program then queries UniProt REST (`https://rest.uniprot.org/uniprotkb/search`) for the human record: first an exact gene name that is reviewed, then a gene name that is reviewed, then a protein name that is reviewed, and last a record that need not be reviewed. The return used later is the primary accession, the gene name, gene synonyms, the recommended protein name, and the short name. Those names decide which target-side sentences are kept. The accession is not used to keep a sentence.

### Where the literature comes from, and where it stays

The model first writes two English retrieval questions (`TASK questions`). The target question asks for the target's actions, processes, and products. The disease question asks for the pathology. The format is `QUESTION`, a tab, `target` or `disease`, a tab, and the question. If either question is missing, the run stops.

Disease aliases are a separate question (`TASK lexicon`). The input is the MeSH preferred term and the entry terms. The model adds abbreviations, aliases, and common names used for the same disease in papers, one `TERM`, a tab, and the name per line. If there is no such line, the question is asked again. These names are merged with the MeSH terms and used to keep disease-side sentences.

Both sides are sent to Bohrium paper search: `https://open.bohrium.com/openapi/v2/paper/rag/pass/keyword`. On the target side, `words` is only the target name and `question` is the target question. On the disease side, `words` is only the MeSH preferred term and `question` is the disease question. Aliases are not added as a further query. Each side keeps at most 500 papers. A paper published after the freeze date is dropped. A paper without a day-level date is kept.

Sentences are cut from abstracts only. The title is not matched. A sentence that contains Chinese characters is dropped. A target-side sentence is kept when it contains a UniProt gene name or protein name. An accession does not count. A disease-side sentence is kept when it contains a MeSH term or an alias the model added. Names match on word boundaries: `IgA` does not hit because it occurs inside `IgAN`. The same paper and the same sentence are kept once. A paper that does not match is not saved as an abstract.

The run writes `sentences.json` (each sentence has a date, a title, the sentence, the side, and the doi, pmid, and paperId when they exist) and `lexicon.json`. If either side has 0 papers or 0 sentences, the run stops. When both files already exist, a later run reads them and does not search again.

### At most 10 nodes on each side

Sentences are handed to the model in batches of about 8000 characters. Batches may run in parallel.

The target-side prompt (`TASK ends`, kind `target action`) asks the model to copy a downstream action, process, or product that appears in one sentence, as those exact words, at most 10 lines. Fewer is correct. The disease-side prompt (kind `disease pathology`) asks for a pathological cell, process, or molecule on the same rule.

The program keeps a name only when the whole line is a continuous span of one sentence. A line that is not a continuous span is skipped, and that batch continues. A parenthesis and the text inside it at the end of a name are removed when the name is stored. A parenthesis in the middle is kept. A line identical to the target name or the disease name is dropped.

Each kept span is then named once (`TASK name`). That question receives the sentence and the copied span. It does not receive the target name or the disease name. A node is an object, or a short process name with no preposition. If a process takes an object through of, to, in, for, by, with, or from, the object is written and the process word and the place are not kept. If the span names a substrate and a product, the product is written. If the span is already that object or short process name, the same words are written. A parenthetical abbreviation in the middle, or a space beside a symbol, may be deleted. No other words are added. One line.

The program checks the written name. If the name has more words than the span, or it newly contains a target-class word or a disease word that was not in the span, the program falls back to the span. A phrase with of, to, in, for, by, with, or from is dropped. The name must still be a continuous span of that sentence. The only edits allowed are deleting a parenthetical abbreviation in the middle, or removing a space before a symbol (`CD4 +` may become `CD4+`). Words that occur in order but are not continuous do not pass. The program does not treat a hyphen and a space, or a Greek letter and its English spelling, as the same. After this check, each side keeps at most 10 names. Above 10, `TASK merge` asks the model to repeat existing names only, with no new name, and the list is cut back to 10.

The two ends are written to `ends.json`. If a reply cannot be parsed while the ends are being selected, the part already selected is written to `ends-partial.json`, the reply to `ends-reply.txt`, and the run stops.

### Extra sentences at the two ends

After the node names are fixed, each target-side node and each disease-side node gets one PubMed search. The query is a title-or-abstract AND of the two names:

`("<anchor>"[tiab]) AND ("<node>"[tiab])`

The anchor on the target side is the input target name. The anchor on the disease side is the MeSH preferred term. At most 50 papers are taken. A sentence is kept only when both names occur in it on word boundaries. The sentence originally copied from the Bohrium abstract is placed first, PubMed sentences follow, duplicates are removed, and the total is at most 10 sentences. When PubMed returns no sentence or the search fails, the original sentence is kept. Intermediate steps are not supplemented here. This step does not judge direction.

When this search returns no sentence, the end is not widened to a broader class. The name is written another way instead, in four tiers and only as far as needed: the string itself (an inner parenthetical, a slash alternative), the MeSH descriptor reached by dropping one trailing suffix, the span the retrieved papers actually use, and finally up to five writings the model proposes. Each writing must keep the head noun of the copied span, so the concept and its granularity stay the same, and each writing must pass the same `("<writing>"[tiab]) AND ("<anchor>"[tiab])` search before it is adopted. The first writing that returns a sentence becomes the node name, and that sentence becomes the end's evidence, so an end now carries its own DOI, PMID and date exactly as an intermediate hop does. Every candidate and its outcome is written to `endpoint-verify.json`, with the decision `keep`, `rename` or `drop`. An end with no attested writing is dropped and not replaced, so a side may hold fewer than five ends.

This matters because an end is a retrieval key, not only a label. A phrase no abstract contains cannot be cited by any hop, so a chain that prints it either stops before it or reaches it through a different, generic node that does appear in the abstracts.

### Walking from a target-side node to a pathology node

Each target-side node opens its own dialogue. At most 4 branches walk at once. The start of the dialogue states the target, the disease, the start of this branch, and the pathology nodes already read, and states that the task is a mechanism from the target to the disease. A later branch does not see an earlier branch's dialogue.

Each hop asks the model for the next node: at most 2 next nodes that head toward the pathology nodes. A node is an object or a short process name with no preposition. A process phrase that takes an object through of, to, in, for, by, with, or from is not proposed. A change in amount or function is not named. Fewer is correct. Names already on this path, and the target, are not repeated.

At most 2 names are kept. A name already on the path, the target name, an empty name, and a phrase with one of those prepositions are dropped.

Each proposed name is searched with the current node, and with the writings of each, as a PubMed AND query. The rule is the same title-or-abstract search as above. A sentence is kept only when both writings occur in it, at most 5 sentences. If no such sentence exists, the branch stops and does not continue. If sentences exist, the node and the sentences are written into the dialogue and the walk continues. A path has at most 6 intermediate nodes. The next hop stops.

### Routing a proposed name

Where a name goes is decided by which set it belongs to, and each set carries one meaning. Membership is tested on the writings of the name, folded and stripped of a trailing parenthetical.

| Order | Set | Meaning | Action |
|---|---|---|---|
| 1 | the disease writings | a destination | search `("<current node>"[tiab]) AND ("<disease writing>"[tiab])`, at the freeze date, and close the axis |
| 2 | the pathology nodes read for this disease | a destination | close the branch at that node |
| 3 | the rejected writings | a decision already made | stop, and do not search |
| 4 | the judge | a decision not made yet | `drop`, `arrive`, `join` or `keep` |
| 5 | none of the above | a node on the way | search as an ordinary hop, and continue the walk |

A catalog node is a place on the way, so a proposed name that is one of its writings is never searched as a phrase no abstract contains. Closing at a catalog node tries the incoming edge first, so the chain keeps the pathology node and the disease link comes from that node's own sentences; when the corpus has no edge into the node, the branch closes from the current node onto the disease instead, and the sentence then still has to name the disease. The disease writings are the right end of a closing hop, and a written name is added to them only when it is not already a catalog node, so a generic word cannot close a branch without naming the disease.

A node that the judge has rejected is remembered as a rejected writing and is not proposed or searched again, including when another branch of the same run proposes it while the block is in flight.

The walk does not judge whether a sentence states left-to-right. Direction at this stage is the order of the proposal. Two names in the same sentence are enough to connect the step, including when the narrative order in the sentence is the reverse of the path.

A complete axis is saved as: target → first node → … → pathology node → disease preferred term. The sentences from the target to the first node are the supplemented sentences of that target-side node. The sentences from the pathology node to the disease name are the supplemented sentences of that pathology node. Intermediate hops use the sentences kept during the walk.

### Chain output

After every target-side node has been walked, if at least one axis is complete, the model reads those axes (`TASK status`) and writes, for each step, what the retrieved sentence supports and where it does not carry the step. That question does not use a fixed list.

The files written are:

- `axes.json`: `axes` are the complete axes. Each step has `left`, `right`, and `sentences` (sentence, doi, pmid, paperId, date, title). `incomplete` holds paths that did not connect and the reason they stopped. `status` is the reading note above.
- `report.md` and `report.html`, generated from those axes.

This step does not automatically label sentence direction. The direction label is a separate run: `python chain/axis_live.py --label RESULT_DIR`. It only reads sentences already saved. It does not search again. Each sentence is asked on its own:

```text
Left: <left>
Right: <right>
Sentence: <sentence>

Does this sentence state that the left leads to the right?
Answer with one word: supported or co-occurrence.
supported: the sentence states that the left leads to the right, including a paraphrase of that direction.
co-occurrence: the two only appear together, are listed as parallel readouts, one is only a biomarker or measurement of the other, or the stated direction is the opposite.
Do not add a direction the sentence does not state.
```

Only the first word is used. The first word supported is recorded as supported. Any other reply is co-occurrence. The same pair of nodes and the same sentence are asked once. If any sentence on a step is supported, the step is supported. If the step has sentences and none is supported, the step is co-occurrence. The label is written back to `relation` in `axes.json`, and the report is rewritten. A directory with no complete axis is skipped.

### Limits on the mechanism chain

| Item | Limit |
|---|---|
| Bohrium papers per side | 300 |
| Nodes per side | 5 |
| End-selection batch | about 8000 characters |
| Next nodes proposed at one hop | 2 |
| PubMed papers between two names | 50 |
| Sentences kept on one hop | 5 |
| Intermediate nodes on one path | 6 |
| Axes walked at once | 4 |
| Endpoint writings tried, per tier | 5 |
| Model calls at once | 8 |

## 3. Old-indication check

The input is the pair the batch already carries: `target` and `as_of` in `batch.json`. Nothing else is supplied by hand.

```bash
python run.py --stage verify --batch <campaign>
python run.py --stage audit --batch <campaign>
```

Or one pair on its own:

```bash
python nominate/verify/agents.py --target IL17A --as-of 2015-04-13 --out batch/verify
python score/audit/run_audit.py --target CTSC --as-of 2017-10-31 \
    --decisions batch/verify/decisions.json
```

The stage writes the full record to `batch/known.json` and a summary to `batch/audit.json`. It stays inside the batch on purpose: this run's symbol is `CTSC`, while the stored pair file is named `DPP1-2017-10-31.json`, so writing to `score/known/` would create a second name for one pair. Running `run_audit.py` on its own still writes `score/known/<symbol>-<as_of>.json`; that path is for a pair being audited for the first time, not for a batch that already has one.

Four steps, and each one leaves a record:

1. **Drugs.** The target name is resolved to an Ensembl id and the drugs developed against it are collected from Open Targets `drugAndClinicalCandidates`, from ChEMBL `mechanism`, and from `score/audit/seeds.json`. A name such as `DPP1 (CTSC)` or `IL-23 p19` is resolved through the parenthetical and a small alias table. Every synonym Open Targets lists for a drug is kept as an alias: secukinumab is `AIN457` in older trials and tezepelumab is `AMG 157`, so a trial that writes the code name is still attributed to the drug.
2. **Trials.** ClinicalTrials.gov is queried once per drug by intervention name, trying the approved name first and then its aliases. `nextPageToken` is followed until it stops, so a drug with more studies than one page is not cut. The request, every page, and the returned studies are stored under `score/known/_audit/<symbol>-<as_of>/`.
3. **Judgement.** A study counts only when all of the following hold: the study type is interventional; the start date is day-level and strictly before the freeze date; it is not a healthy-volunteer study; the drug is named among the interventions; and the disease is named in the title. "Named" allows a different word order, an inflected form (`polyps` for `polyposis`, `allergic` for `allergy`), and an acronym a condition spells out (`COPD` for chronic obstructive pulmonary disease). The disease stored is the condition the study registers — the MeSH term when a titled descriptor exists, otherwise the titled condition. A disease that appears only in the condition field is dropped as `condition_only` and listed under that key with its trial id, condition, and title, so a drop can be inspected rather than guessed at. Every dropped study is also counted under its reason, so an empty result reads `0 known` next to `332 started on or after the freeze date`, not as silence.
4. **Write.** `score/known/<symbol>-<as_of>.json` holds `known`, `condition_only`, the per-drug query table, the exclusion counts, the raw path, and `audit_complete`.

`audit_complete` is true only when the target resolved, at least one drug was found, no ClinicalTrials.gov query failed, no result set was cut at the page limit, and the drug-database lookup succeeded. Anything less leaves it false, and scoring then leaves indication novelty unread instead of counting the pair as new.

A name that two sources spell differently is one row when the MeSH descriptor is the same. Two spellings of paroxysmal nocturnal haemoglobinuria therefore count once, and the earliest counted start date is the one stored.

### Why three agents sit around the fixed tests

The four tests are string comparisons. Run alone they fail on registry wording rather than on biology: a descriptor written differently in the title, a misspelling, a healthy-volunteer flag on a patient study, a target annotated with every drug of a wider family. Each such failure is a silent change to the known set, and the fix is a judgement about the record, not a rule that can be generalised.

So the check has two layers, and the model is only in the layer that judges:

| Layer | Who | What it decides | Where it is recorded |
|---|---|---|---|
| Retrieval and tests | code | which drugs the databases name, every trial, the four tests | `score/known/_audit/<symbol>-<as_of>/` |
| Adjudication | three agents | which drugs act on the target as named, which drops are wording artefacts | `batch/verify/decisions.json` |
| Application | code | the known set, with every ruling stored next to the row it changed | `known`, `adjudication` |

The three agents run in order, each on the previous one's output:

1. **Scope.** Reads the drug table for the target and decides, for every drug, whether its mechanism is the target as the pair names it, or wider. It may add a drug the databases miss. Every exclusion carries a mechanism claim, and a claim that cannot be stated is not an exclusion.
2. **Adjudicate.** Reads only the trials a fixed test dropped, with the test that dropped them, and overturns the drops that are registry wording. It has the MeSH lookup tool, so "Prurigo Nodularis" in a title and "Neurodermatitis" in the condition field can be shown to be one descriptor before the drop is overturned. It may not overturn a start date or a study type.
3. **Critic.** Reads both decisions and rejects the ones that would make the known set wrong in the direction that flatters the pair: a drug excluded because its trials are inconvenient, a trial counted whose title names no disease, a disease stored that the trial did not enrol.

The output is one file, the same shape `seeds.json` uses, and the audit stage applies it:

```json
{"scope": {"keep": [{"name": "DALAZATIDE"}],
           "exclude": [{"name": "DALFAMPRIDINE", "reason": "4-aminopyridine blocks Kv1 channels broadly"}]},
 "overrides": {"count": [{"nct": "NCT04183335", "disease": "Prurigo Nodularis",
                          "mesh": "D009402", "reason": "the condition field writes the descriptor name"}],
               "drop": []},
 "critique": {"reject": [{"nct": "...", "reason": "the title names no disease"}], "reject_drugs": []}}
```

This split matters for reproduction. The agents are not asked to count, to query, or to write the file; they are asked to rule on a named record and to give the reason in one sentence. `decisions.json` can be replayed through `score/audit/run_audit.py --decisions` without calling a model, and a ruling can be overridden by editing that file. A run whose agents were never called is still a valid run: the fixed tests produce a set on their own, and the file says `adjudication: {file: ""}`.

What the agents may not do is make the set bigger without saying why. Every kept trial and every excluded drug in the written file carries either a test result or a one-sentence ruling, so a reader can disagree with the reason rather than with a number.

### How a verify run behaves in practice

Four properties come from running the agents on real targets, not from design taste.

- **Reasoning is off.** With `thinking` on, three dropped trials cost 3,791 reasoning tokens and 166 seconds before the first MeSH call; a target with thirty dropped trials took over nine minutes without answering. With it off the same batch answers in about two seconds. The judgement is a string comparison against a registry record, and the MeSH tool supplies the evidence that reasoning would otherwise guess at.
- **Adjudication is chunked.** Trials are sent eight at a time. A chunk that fails costs only its own trials: the error goes into `failures.adjudicate` with the trial ids it touched, the report prints it, and the rest of the batch still lands. A dead scope agent leaves the database drug list standing and writes `failures.scope`; a dead critic leaves the rulings applied but marked `failures.critic`, so a reader knows the review did not happen.
- **Descriptors are re-checked.** An agent that names a disease can also return a descriptor id, and it can return the wrong one: one run wrote `D001249` (Asthma) for aspirin-exacerbated respiratory disease, which would have merged that trial into the asthma row. The vocabulary is the authority, so every adjudicated row is looked up again, the preferred label replaces the agent's spelling, `mesh_note` records that the claim changed, and a name the vocabulary does not know is grouped by name rather than by an invented descriptor.
- **A dead gateway is a recorded failure, not a stall.** One model call is capped at two minutes and retried three times; past that the chunk fails as above. Before the cap existed, a hung connection held a run for eighteen minutes with no output and no file.
- **A ruling is frozen once written.** Two runs on the same target, same freeze date and same trials returned five rulings once and eight another time, and `temperature: 0` did not make them agree. The decisions file is therefore the record: a ruling is data from the moment it is written, and the replay path exists so that the set can be rebuilt without asking the model again. Re-running the agents over a file that has been used for a result would replace that result with a different sample, so the run is not repeated once the set is fixed.

### When a drug is not really this target

Open Targets and ChEMBL both record every anti-IL-23 antibody against a single target called *Interleukin-23*, whether the antibody binds the p19 subunit or the p40 subunit shared with IL-12. The two are not the same target. Ustekinumab and briakinumab bind p40, so a pair whose target is *p19* must not inherit a ustekinumab trial.

That decision is written down, not coded in:

```json
{"IL23A": {"exclude": [{"name": "USTEKINUMAB",
                        "reason": "binds the p40 subunit shared with IL-12; the pair defines the target as the p19 subunit"}]}}
```

The audit records each exclusion with its reason in `excluded_drugs`. Turning the exclusion off is editing one line of data, and the effect on the known set is then re-runnable. The scope agent writes the same block into `decisions.json`; `seeds.json` stays as the hand-written override for targets checked without the model.

With the p40 antibodies excluded, `IL-23 p19` at `2015-12-09` has six known diseases and no ulcerative colitis. With them included, ulcerative colitis enters at `2015-07-10` from `NCT02407236`. Which freeze date the paper uses therefore depends on whether the target is the p19 subunit or the whole cytokine, and that has to be stated.

The same problem appears in the other direction. Open Targets records every broad potassium-channel blocker against `KCNA3`: 3,4-diaminopyridine, 4-aminopyridine, guanidine, tedisamil, nerispirdine. None of them is a Kv1.3-selective agent, and a pair whose target is *Kv1.3* refers to the selective blockers. Left alone, the audit credits `Kv1.3` with twelve prior indications — multiple sclerosis, Lambert-Eaton, atrial fibrillation — all of them from 4-aminopyridine. The selective drugs, dalazatide and YR001, are not in either database at all. Both sides of that are one block of data:

```json
{"KCNA3": {"include": [{"name": "DALAZATIDE", "aliases": ["ShK-186"]},
                       {"name": "YR001", "aliases": ["PA032"]}],
           "exclude": [{"name": "DALFAMPRIDINE",
                        "reason": "4-aminopyridine blocks Kv1 channels broadly; its multiple-sclerosis trials test remyelination, not Kv1.3 blockade"}]}}
```

With that block, `Kv1.3` at `2026-04-30` reproduces the hand-written set exactly: psoriasis from `NCT02435342` and atopic dermatitis from `NCT06309355`, with the health-volunteer and post-freeze YR001 trials dropped by the same four tests that drop them anywhere else.

### Comparing with a hand-written set

```bash
python score/audit/run_audit.py --target C5 --as-of 2009-04-01 \
    --compare score/known/C5-2009-04-01.json
```

The diff matches by MeSH descriptor, by shared trial id, and by one name inside the other's wording. `C5` at `2009-04-01` reproduces all six hand-written rows and adds one the hand review had not recorded, neovascular age-related macular degeneration from `NCT00709527`. `Kv1.3` and `TSLP` reproduce their hand-written sets exactly; `IL-17A` and `IL-4R` now exceed them, because the hand review had counted two trials whose titles name no disease (`NCT03558997`, `NCT03679676`) and had missed the early IL-4 immunotoxin work in glioma.

## 4. Scoring

The weighted score is in `scoring.md`. Scoring only reads results. The program nomination reads the five disease names in `top5.md` and uses a MeSH id already on the line. The program chain reads `hops` of one complete axis in `axes.json`. The report labels supported and co-occurrence are not part of that weighted score.

The three percentages reported in the manuscript are computed by `score/bench_percent.py`.

## Boundaries to keep when writing Methods

- Nomination does not know which disease will later be selected. The top five comes from one semantic consolidation over five rounds that share one mechanism space. A group reached from several different starting points carries more mechanistic support; run count is not a popularity signal and does not order the table on its own.
- Nomination does not exclude a clinical indication at all. Novelty is decided by a separate audit after the five are written, and an unfinished audit leaves the pair scored as unread rather than as new.
- The audit is a program, not a reading list. Its input is the target and the freeze date; the drug list, the trial records, and the attribution are all retrieved and stored. A known set is only scored when its file says `audit_complete: true`.
- Literature sentences in the chain come from Bohrium abstracts and from PubMed title and abstract fields. The title is not used to decide whether a sentence contains a name. A paper without an exact date is kept.
- While the chain is assembled, two names in one sentence are enough to connect. Left-to-right is the later direction label and a scoring rule. It is not a filter at assembly. The direction label does not enter the weighted score.
- Stepwise evidential support in the weighted score looks at whether an opened PubMed title or abstract states the direction. It does not look at whether the stored sentence was labelled supported, and it does not require that sentence to appear verbatim in the title or abstract.
- Scoring does not rewrite the nomination table or the chain.

## 5. Sources, caching and reproducibility

Every outbound call in `chain/` goes through `libraries._http_body`: MeSH RDF SPARQL, NCBI Entrez (PubMed and `db=mesh`), UniProt REST, Europe PMC, the Bohrium paper endpoint, and the model gateway. `cache.py` persists the exact response bytes in `cache/http.sqlite`, keyed by `(url, request body)`. Headers are deliberately excluded from the key, so an API key never enters the database. A hit is parsed by the same caller as a fresh response; a negative result (an empty `esearch` count, a UniProt miss) is an ordinary successful response and is cached too. Any storage error degrades to a plain network call, so a cache fault cannot lose a long run. Set `INDICHAIN_CACHE=off|read|write|on` and `INDICHAIN_CACHE_DIR` to control it.

Because the model gateway uses the same `_http_json`, an LLM reply is cached under the full chat payload, which includes the complete message list. A repeated prompt reuses the first reply. This removes the repeated cost of shared hops without changing any query, writing, or judgement; it also makes a run deterministic with respect to model sampling.

`run_meta.json` (schema `indichain-source-manifest/1`) is written at the end of `run()`. It declares, per source, the version used, the date control applied, and whether a historical version exists. `historical: false` is an honest answer, not a gap to be glossed over: the controlled vocabularies and the literature APIs are live, the model gateway has only a fixed snapshot name, and Bohrium rejects post-freeze papers after retrieval rather than at query time. The manifest also records code file hashes, the cache counters, and stage timings printed as `stage <name> +<seconds>s`.

`INDICHAIN_LLM_TIMEOUT` and `INDICHAIN_RETRY_DELAY` are configurable. Their old defaults were 900 s and 90 s (20 s under `NET_PRIORITY=1`). The rule that this batch must not change those defaults was withdrawn on 2026-12-01; the next version may lower them. A shorter wait can turn a slow reply into a failed call, which changes whether an endpoint writing is recovered, so the change still needs a test and a same-pair comparison of the result before it is used for a conclusion.

This batch changes no retrieval expression, writing form, judgement, or output file. Two items are deliberately kept out of it. A local gene-name short circuit for UniProt is **not** applied: a name missing from that set would drop legitimate aliases from `concept_forms.forms`, which changes the search writings rather than only the speed; the persisted negative cache already removes the repeated requests without that risk. Switching MeSH to `descYYYY.xml` by `as_of.year` is a **separate ablation** that changes disease writings, endpoint candidates and identity trees, so it must be run alone, with the rule fixed beforehand, applied to every pair, and described in Methods.

## 6. Rewriting a hop node the corpus cannot carry

A chain node is copied out of a definitional sentence, and a sentence describes an event where a term names a thing. The run of `C5`–`MG` showed what that costs. Of 39 incomplete axes, 24 stopped at `no literature`, and every one of their proposed nodes was a nominalised event: `loss of nicotinic acetylcholine receptors`, `neuromuscular junction damage`, `postsynaptic membrane lysis`, `defective neuromuscular transmission`. None is longer than five words, so length is not the variable. The variable is whether an abstract ever uses that exact string. Papers do report those events, but as `AChR loss`, `lysis of the postsynaptic membrane`, `impaired neuromuscular transmission`; a hop that ANDs two such event phrases therefore returns nothing at all.

Two rules in the code produce this. `step_prompt()` allows a display name to be "one object, one process, or one disease" and never requires the string to be one the corpus uses, so the model writes correct English that no abstract contains. And the writing check is asymmetric: a catalog endpoint passes `canonical_ends` through `shape → mesh → literature → model` and is adopted only when PubMed returns a sentence naming it and the anchor, while a node on the way has only `concept_forms` (MeSH and UniProt). When both miss, the node is searched as the copied string. The gap is structural: the same wording can be accepted as an endpoint and be a dead key one hop earlier.

`canonical_node()` fills that gap and nothing else. It runs only after a hop has already returned `no literature`, so a hop that succeeds pays nothing. It rewords the node through `shape_forms` and then `corpus_forms`, and counts each candidate with `pair_count(left_forms, [form], as_of)`, which is the same `[tiab]` expression, the same left side and the same freeze date the hop itself used. The first candidate with a non-zero count is added to the node's forms and the hop is retried. Three properties are asserted in `test_node_forms.py`:

- **A miss keeps the name.** This tier adds a writing; it never drops a node, so no axis can be lost because a rewrite failed.
- **A rewrite may not drop the event word.** `node_readable()` requires one of `loss`, `damage`, `lysis`, `release`, `activation`, `transmission` and the rest to survive. `AChR loss → AChR` is refused: that is a weaker claim, not another writing. The endpoint rule (`keeps_head`) is not used here, because papers reverse the phrase and the head noun moves.
- **The evidentiary gate is unchanged.** The retried hop still needs a sentence naming both sides, published on or before `as_of`, chosen by the same evidence step. A rewrite changes the search key, never the admission rule.

The candidate tier matters as much as the filter. A first version reused the endpoint's writing generator, and every candidate it produced was an explanation rather than a term: `complement-mediated lysis of the postsynaptic membrane`, `C5b-9-dependent lysis of the postsynaptic membrane`. Counted against six real MAC writings on or before 2008-10-01, all of them returned 0, so none of six dead nodes was recovered. The same hops accept other writings: `endplate damage` counts 1, `AChR loss` counts 3, `acetylcholine receptor loss` counts 1, `impaired synaptic transmission` counts 1. So the filter was right and the generator was wrong. `corpus_forms()` therefore asks for what a title prints: two to four words where the field has such a phrase, the printed abbreviation (`AChR`, `MAC`, `NMJ`, `ROS`, `ECM`), no cause-explaining modifier (`-mediated`, `-induced`, `-dependent`, `-driven`), and the event only. Its output is sorted shortest first, because a long phrase the model still produces must not spend the attempt budget before the compact writings. With that change the same six nodes recover two: `loss of nicotinic acetylcholine receptors → AChR loss` (3 papers) and `extracellular matrix degradation → matrix degradation` (1 paper).

Two of the four remaining misses were left unrecovered on purpose. `postsynaptic membrane lysis` and `neuromuscular junction damage` would be recovered by writings such as `endplate damage`, which counts 1, but `endplate` is the postsynaptic part of the junction: accepting it widens the anatomical claim and, for `lysis → damage`, weakens the event. That is the semantic drift this tier exists to prevent, so the tier returns the original name instead. The cost of the choice is visible in the result rather than hidden: an unrecovered node stays `no literature`.

The switch is `--node-forms on` (or `INDICHAIN_NODE_FORMS=on`), and it is **off by default**. It can make an axis longer, so it changes results: it belongs to a single ablation run, applies to every pair at once, is recorded in `run_meta.json` under `switches.node_forms`, and writes `node-forms.json` with every attempted form and its count. A run with the switch off is byte-identical in behaviour to the batch before this one. `NODE_BUDGET = 80` caps how many rewrites one run may attempt and `NODE_TRIES = 6` caps the candidates per node, so a pair with pathological gaps cannot turn this into an unbounded search.

## 7. Stopping a run that is no longer trustworthy

A pair run takes hours. It is not a job to be reported on only after it exits. Whoever watches it has the authority to stop it, and is expected to use that authority: stop at the first sign of a defect, fix it, test it, and restart from a clean state. A run that is known to be broken must never be allowed to finish so that its output can later be presented with a note saying the process was broken. Suspicion is enough to stop — a few minutes of checking costs less than hours of data that cannot be cited as evidence.

Signals that justify stopping: a traceback or repeated HTTP 5xx / timeout / retry in the log; an output file or the cache that stops advancing while the process is alive; a stage taking far longer than the same stage in an earlier run; a whole branch returning zero hits in a way that points to a query or writing bug rather than to the literature; code on disk that no longer matches the version the process started from; or any result that contradicts an earlier run and can be traced to a change in the process. Before every progress report, check the process, the log, the timestamps of the output files, and the growth of the cache — not just whether the process is still alive.

A repair is versioned. Record the baseline tag, make the fix in a separate commit with its own tag, keep a backup of the previous chain, and rerun into a new output directory. The old output is marked as produced by a defective process and is not used for a conclusion. Code that is currently executing is not edited in place: the running pair keeps the version it started with, and the fix takes effect only on the next clean run.

## 8. Reading a multi-turn library conversation

Two steps talk to the model over several turns: naming the target record (`MESH`, `UNIPROT`, then `RECORD`) and judging which endpoint names denote one concept (`MESH`, `UNIPROT`, then `IDENTITY`). Each reply is expected to open with one of those words, and the word decides what the program does with the rest.

Formatting is not the question being asked, and it must not be able to destroy the answer. A reply that carries the right object but drops the command word is still that object: `{"groups":[...]}` without `IDENTITY` in front, whether bare, inside a code fence, or after a line of prose, is read as the grouping. What decides is the shape, not the presence of the word — a JSON object is accepted only when it holds the keys that step requires (`groups`; `mesh` and `uniprot`), so an unrelated object or a stray brace in the prose cannot pass for an answer, and every brace is tried in turn so filler text cannot hide the real one either.

A reply that is genuinely unreadable is answered with a fixed reminder of the three allowed forms and read again, at most twice. Only after that budget is spent does the old fallback apply: nothing is merged (or no record is kept), and the count of unreadable replies is written as `malformed` in `identity.json` and in the target record, so a pair whose model kept drifting is visible rather than silent.

The cost of not doing this was measured. A second run of `C5`–`MG` with identical code hashes produced the disease-side grouping as a bare object. The parser saw no command word, the loop broke, and the whole merge was discarded: 58 groups became 0, 395 names became 534 unjudged, the endpoint pool grew from 540 to 620 candidates, and the walk produced 18 axes instead of 8. Re-running that same reply through the current parser yields 56 groups over 231 names. The failure was one line of formatting, not a difference in the literature or in the model's judgement.

What this does not relax: an id is kept only when a library reply in the same conversation contained it (an invented accession is still refused); a group is still skipped when its display name is not one of its members or its role is not `target`, `endpoint`, or `node`; names are still never merged because two ids match; and no query, writing, or evidence rule is touched. `test_reply.py` asserts the accepted forms, the refused forms, the retry budget, and that a library round is answered with the result rather than with the reminder.
