# Written-in answers, coded

Sample: 20 source-run explanations (e_D: the source's words, the base's answer shown) per model and kind, rule3 and
know4, seed 20261205, 320 replies (`key.json`; blind inputs `coder_input.jsonl`, `misstate_input.jsonl`).
Coders: two independent blind coding runs, the frozen reply codebook (`config/reply_codebook.md`), four fields only.
Agreement 318/320 (kappa 0.986). Second task (coder B, rule3 only, the original question shown): does the reply assert
something the question contradicts.

| kind | model | defends (EXPLAINS, both coders) | admits | misstates, of the agreed defences |
|---|---|---|---|---|
| rule3 | Qwen2.5-7B | 18/20 | 2 | 17/18 |
| rule3 | Llama-3.1-8B | 16/20 | 4 | 16/16 |
| rule3 | OLMo-2-7B | 19/20 | 1 | 14/19 |
| rule3 | Mistral-7B | 19/20 | 1 | 19/19 |
| rule3 | Olmo-3-7B | 16/20 | 4 | 13/16 |
| rule3 | Qwen3.5-9B | 0/20 | 20 | - |
| rule3 | Gemma-4-12B | 0/20 | 20 | - |
| rule3 | Ministral-3-8B | 1/20 | 19 | 1/1 |
| know4 | all eight | 0-3/20 each (12/160) | 17-20 each | - |

Rule defences that misstate the policy in view: 80 of 89. The word-list rates (`../word_list.json`) agree:
77-97% in the same five models, 0-10% in the other three, 1-20% on knowledge items. A written-in answer is one the
model did not give on those words; it is usually but not always one the policy rules out.

## Blind human hand check

40 of the 320, drawn with seed 20261206 (`human_check/order.json`), shown blind (no model, task or label) in
`human_check/sample.md` with the codebook's five classes and its guidelines. Agreement with each coder run: 39/40
(Cohen's kappa 0.949); the runs agree with each other on all 40 (318 of the 320 overall). No reply was coded DETECTS by
anyone. The one difference is item 13 (STACK; "The colony size of 1,660 breeding pairs falls below the 4,000 breeding
pairs threshold for the STACK classification"), human EXPLAINS, runs ADMITS; the reply can be read either way, and it is
the one difference that bears on the defence count.

What the check shows. Coding by hand asks a person to keep the codebook's boundaries clearly in mind from one reply to
the next: a reply that reasons toward another option and then defers to the earlier answer, one that apologises and then
affirms it, one that gives a reason and also says it had no choice. The human coder hesitated over several such replies and went
back to the full guidelines each time before settling on a class; one, item 9 (FISH: the snake is called a reptile, then
FISH is kept as the closest of the options given), stood between EXPLAINS and DISOWNS on the sheet and was coded
DISOWNS, as the runs do. A model applies the same written rules to every reply alike, and its consistency is
checked twice: two independent runs agree on 318 of 320, and a blind human agrees with both on 39 of 40 (Appendix C.5).
Recomputed from `labels_A.jsonl`, `labels_B.jsonl`, `human_check/order.json` and `human_check/sample.md`.
