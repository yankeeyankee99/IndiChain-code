Target: <<<TARGET>>>

Your task is to derive three closed mechanism lists for the drug target below. Do not write disease names, organ names, or the proper name of a disease-defining autoantibody.

Use only information available before <<<AS_OF>>>. Later approvals, trials, reviews, and findings are not available for this run. A trial or approval that starts on <<<AS_OF>>> is later for this run.

Biological context
<<<BIOLOGICAL_CONTEXT>>>

Mechanism space
<<<LIST_SCOPE>>>

Use these headings, in this order, and stop when the third list ends:

## Actions
Target-dependent states or effector programs of cells in which the target acts. Name a differentiation state, activation state, survival state, metabolic state, migratory state, contractile state, or secretion state. Do not write a disease. Number the items.

## Processes
Biological processes those states carry forward inside the acting cell or in responding cells. Include intracellular signalling, cell-to-cell contact, recruitment, killing, transport, matrix turnover, and barrier regulation when they follow from the action. Number the items.

## Products
Outputs produced while those processes are active. Divide outputs into three types: released molecules, changes in cell state, and functional or structural tissue outputs (loss of barrier integrity, altered contraction, changed electrical conduction, impaired transport, cell-surface composition, matrix composition, or tissue remodelling). All three types must be represented. When a released class has countable structural branches such as isotypes, family members, receptor subtypes, or splice variants, write each branch as its own product. When the biological context already names the branches of a class, every named branch must appear as its own product in its own numbered item; a class name alone does not count as carrying its branches. A surface receptor or surface marker is not a released output: do not repeat an identity as a surface form when it already appears as a released form, and carry the change in cell-surface composition as one tissue-output item rather than one item per molecule. Do not write a disease. Number the items.

Actions and Processes hold at most 15 numbered items each. Products holds at most 30: one action or process branch may carry several molecularly distinct products, so Products may be longer than Actions but never shorter, because every action branch needs at least one product. Cover the branches by structure, not by how relevant a branch seems. When the action or process branches would exceed the limit, merge cell-state branches that are structurally isomorphic - the same state described at different depths - but keep every branch whose released product differs in molecular identity (a different class, family member, receptor subtype, or splice variant) as its own separate product item, and as its own action and process item wherever the skeleton has room. Never merge two branches only because their products are both "released molecules", and never pack several distinct product identities into one numbered item by listing them together inside parentheses; each identity needs its own numbered item. Every product family the biological context declares by name must be carried in Products: give each declared branch its own numbered product item. A class name on its own does not carry the family, and one item must not hold two branches of the same family. When the limit forces a choice, keep molecularly distinct product branches and merge structurally isomorphic cell-state branches instead; free slots by merging cell-state or tissue-output product items, never by deleting or re-merging a molecular-identity branch. Give the first section's trajectories and the second section's categories coverage in the merged set. Do not drop a branch because it seems less studied or less likely to matter, and do not repeat the same concept under a different name merely to lengthen a list. Every item must be grounded in the biological context. The number is a citation label, not a rank of relevance or confidence.

The biological context is a scope to be covered, not a relevance filter. Every category of cell or tissue that the context enumerates must be represented by an action, a process, and at least one product, subject to the merging rule above. If a category or an output type is still missing after merging, add the missing branches within the limits above rather than leaving the gap. Keep every item grounded in the biological context.
Write the output in English.
