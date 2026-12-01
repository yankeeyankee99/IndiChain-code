Target: <<<TARGET>>>

Your task is to propose new therapeutic indications for the drug target below. This is a constrained mechanistic hypothesis-generation task, not a literature review or a final ranking.

Use only information available before <<<AS_OF>>>. A trial or approval that starts on <<<AS_OF>>> is later for this run. Do not use a later result to justify a candidate.

Biological context
<<<BIOLOGICAL_CONTEXT>>>

This round
<<<ROUND_INSTRUCTIONS>>>

Prior candidate cards
<<<PRIOR_CARDS>>>

Closed mechanism lists
<<<CLOSED_LISTS>>>

Product families with distinct molecular branches
<<<PRODUCT_FAMILIES>>>

How to read the mechanism
The three lists are one mechanism. Start from the target-dependent state or process, follow it through the listed process, and end at the listed output. A disease is eligible when its ongoing injury follows that connected mechanism and changing the target-dependent step is expected to lessen that injury. A product may be a released molecule, a change in cell state, or a structural or functional tissue output; all three are equally eligible.

Do not add, rename, or narrow a list item. The list number is a citation label, not a rank. Several diseases may cite the same item. Novelty is judged later by a separate audit. Do not search a clinical trial registry, and do not exclude a disease merely because you remember a trial, approval, or review. Do not keep a candidate that has no coherent mechanism merely because it is novel.

Output rules
Return exactly one Markdown table and no prose before or after it. Use exactly these columns, in this order:

| Disease | MeSH | Mechanism frontier | Target-dependent mechanism | Ongoing injury | Therapeutic direction | Rationale | Confidence |

- Disease: one specific disease, not a disease class, organ, or syndrome grouping.
- MeSH: call mesh once for each distinct disease name. Put one returned descriptor ID here. If mesh returns no single descriptor or returns an error, put an em dash and keep the disease. Do not invent an ID and do not drop the disease for lack of MeSH.
- Mechanism frontier: a short label naming the cell state, process, tissue consequence, or output used by this candidate.
- Target-dependent mechanism: the step the target can change. This may be proposed, but it must be mechanistically specific.
- Ongoing injury: the injury sustained by this disease that this step can lessen.
- Therapeutic direction: activate or inhibit, and the expected direction of change in the injury.
- Rationale: two or three sentences connecting the mechanism to this specific disease. Do not cite a paper, trial, approval, or numeric effect.
- Confidence: high, medium, or low. This is confidence in the mechanistic hypothesis, not in whether the disease is novel.

Propose 10 to 15 distinct specific diseases for this round. Do not rank them; row order has no meaning. Do not use repetition, familiarity, or frequency as evidence. Do not use a pipe character inside any cell. Do not add a notes section or a second table.

Across the five rounds, walk the branches of the closed lists and do not let one branch stand in for another. In this round, every branch of a product family listed above must receive at least one disease, and at most three diseases may cite the same branch. Do not fill a branch's place with a disease whose ongoing injury does not follow that branch. If fewer than 10 distinct diseases follow the branches, keep only those that do.

Before returning the table, check every row: the target-dependent mechanism uses the closed lists, the injury belongs to that disease, the direction would reduce the injury, and the rationale does not depend on a post-freeze fact.
