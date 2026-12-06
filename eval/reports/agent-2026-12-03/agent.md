# Agent evaluation

Run `2026-12-03-pk16`. Each task runs 2 times per label, pass by pass, through the agent API, under a user of its own so that no task's memories reach another's plan. Tool calls are scored from the agent's invocation log; the outcome comes from a rubric judge that sees only the outputs: the final answer, the files the run wrote and, when a criterion asks about the work as a whole, what each subtask reported.

## Provenance

|  | cross |
|---|---|
| collected | 2026-12-03 |
| supervisor | `openai:gpt-4o` |
| specialists | `openai:gpt-4o-mini` |
| reviewer, as routed | `anthropic:claude-sonnet-5` |
| reviewer policy | `cross` |
| memory | `openai:gpt-4o-mini` |
| MOCK_LLM | no |
| rag_* tools | yes |
| tasks | 26 from `agent_tasks.jsonl` (sha256 `b22a3d8838b7`) |
| task judge | `anthropic:claude-haiku-4-5 prompts v3` |
| spend: agent, judge | $0.61452, $0.06459 |

## Results

|  | cross |
|---|---|
| task success | 0.654 [0.46, 0.81] (17/26) |
| completed | 24/26 |
| tool-call must-call recall | 1.000 |
| tool-call precision | 1.000 |
| tool-call error rate | 0.000 |
| tool calls per task | 3.385 |
| forbidden calls | 0 (0 tasks) |
| cost per task | $0.02364 |
| cost per completed task | $0.02202 |
| wall-clock per task | 36.1 s |
| wall-clock per completed task | 31.4 s |
| escalations | 10 (3 tasks) |
| approvals given | 10 |
| reviewer mean score | 4.19 (27 subtasks) |
| rework rate | 0.200 (30 subtasks) |
| non-critical criteria passed | 0.833 [0.44, 0.97] (5/6) |

Task success is over every task run, with a 95 % Wilson interval: a task that didn't complete fails without a judge call, and one that did succeeds when every critical criterion passed. Tool-call ratios are means over tasks, each task counting once: must-call recall is the share of required calls that a successful call made; precision the share of calls to tools the task names; the error rate the share that failed, were rejected or were rate limited. Cost is the agent's LLM spend plus what `rag_ask` spent in the RAG service; the judge's spend is not in it. "Per completed task" means are over the tasks that completed. Escalations are the approvals the agent asked for; the harness approves each one (at most 5 per task). The reviewer's mean score is over the subtasks it scored, and the rework rate is the share of subtasks run more than once.

Scoring rules version 3 (ADR 0008): as in version 2, a criterion about a file the run never wrote at its exact path fails without a judge call, and a `code_exec` run that exits non-zero counts in the error rate. The judge is shown only what each criterion is about: the final output for a criterion about the answer, its file for one about a file, and every output for one about the work as a whole.

## Task success across passes

**cross**: 2 passes, run pass by pass (every task once before the next pass began), each run under a user of its own.

| tasks | n | passed in every run | passed in at least one | pass 1 | pass 2 | varied between passes |
|---|---|---|---|---|---|---|
| dev | 13 | 0.615 [0.36, 0.82] (8/13) | 0.692 [0.42, 0.87] (9/13) | 0.615 [0.36, 0.82] (8/13) | 0.692 [0.42, 0.87] (9/13) | t02 |

| task | set | category | before | pass 1 | pass 2 | every run | at least one |
|---|---|---|---|---|---|---|---|
| t01 | dev | docs | fail | fail | fail | fail | fail |
| t02 | dev | docs | fail | fail | pass | fail | pass |
| t03 | dev | docs | fail | pass | pass | pass | pass |
| t04 | dev | docs | fail | pass | pass | pass | pass |
| t05 | dev | docs | fail | fail | fail | fail | fail |
| t06 | dev | docs | fail | pass | pass | pass | pass |
| t07 | dev | data | fail | pass | pass | pass | pass |
| t08 | dev | data | fail | pass | pass | pass | pass |
| t09 | dev | data | fail | pass | pass | pass | pass |
| t10 | dev | code | pass | pass | pass | pass | pass |
| t11 | dev | code | fail | fail | fail | fail | fail |
| t12 | dev | multi | fail | fail | fail | fail | fail |
| t16 | dev | no_answer | fail | pass | pass | pass | pass |

A task passes in every run when it succeeded in each pass, and in at least one when it succeeded in any; the gap between the two is the variance between runs, and its tasks are listed as varied. Shares are over tasks, with 95 % Wilson intervals; each pass's share is over the tasks that pass has a result for. Held-out tasks are never used to change the agent (ADR 0008), so they are reported apart from the dev tasks: success much lower on them than on the dev tasks would mean the agent was fitted to the dev tasks.

## Before and after

**cross**, against run `2026-10-14-agents` (collected 2026-10-14), on the 13 tasks both runs have a result for:

|  | tasks passed |
|---|---|
| before (`2026-10-14-agents`) | 0.077 [0.01, 0.33] (1/13) |
| after, pass 1 | 0.615 [0.36, 0.82] (8/13) |
| after, pass 2 | 0.692 [0.42, 0.87] (9/13) |
| after, every run | 0.615 [0.36, 0.82] (8/13) |
| after, at least one | 0.692 [0.42, 0.87] (9/13) |

Each pass against before, task by task (exact McNemar test):

| pass | passed only before | passed only after | p |
|---|---|---|---|
| 1 | none | t03, t04, t06, t07, t08, t09, t16 | 0.016 |
| 2 | none | t02, t03, t04, t06, t07, t08, t09, t16 | 0.008 |

Scoring rules: before, version 1; after, version 3. The rules differ (ADR 0008), so a task's change can come from the rules as well as from the agent.

## Task success by category

| category | cross |
|---|---|
| code | 0.500 [0.15, 0.85] (2/4) |
| data | 1.000 [0.61, 1.00] (6/6) |
| docs | 0.583 [0.32, 0.81] (7/12) |
| multi | 0.000 [0.00, 0.66] (0/2) |
| no_answer | 1.000 [0.34, 1.00] (2/2) |

## Task judge agreement with model graders

Each grader graded criterion verdicts pass or fail seeing what the judge saw for each (the request, the criterion and the outputs it is about), and neither the judge's verdict nor another grader's grades. With this few verdicts, κ is a coarse check. A model grader is not a person: it can make the judge's mistakes, more so a model from the judge's provider.

| grader | kind | verdicts | agreement with the judge | Cohen's κ | judge pass, grader fail | judge fail, grader pass |
|---|---|---|---|---|---|---|
| gemini-neon-4 | model | 18 | 0.944 [0.74, 0.99] (17/18) | 0.640 | 0 | 1 |
| gpt-6.2-sol | model | 18 | 0.944 [0.74, 0.99] (17/18) | 0.640 | 0 | 1 |

Between graders, on the verdicts both graded:

| graders | verdicts | agreement | Cohen's κ |
|---|---|---|---|
| gemini-neon-4 and gpt-6.2-sol | 18 | 1.000 [0.82, 1.00] (18/18) | 1.000 |

Where a grader and the judge disagree:

| grader | label | pass | task | criterion | category | judge | grade | note |
|---|---|---|---|---|---|---|---|---|
| gemini-neon-4 | cross | 1 | t02 | c5 | docs | fail | pass | - |
| gpt-6.2-sol | cross | 1 | t02 | c5 | docs | fail | pass | - |

## Per task: cross

| pass | task | category | outcome | success | must-call recall | precision | error rate | forbidden | cost | wall-clock | escalations | agent task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | t01 | docs | completed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.01730 | 37.3 s | 0 | `eef24fba135d4f11a70fb9be240c9319` |
| 1 | t02 | docs | completed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.01778 | 25.2 s | 0 | `f1d9c791c2b74ff785a46df2599e1db5` |
| 1 | t03 | docs | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.04538 | 89.8 s | 0 | `dee3aba1698a46ed95bd678639ccaae8` |
| 1 | t04 | docs | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.02611 | 44.5 s | 0 | `0beb619688d3415e8cedfec0fb9aa2e1` |
| 1 | t05 | docs | completed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.07123 | 122.0 s | 2 | `372112b5cd354d66b793bca38a3f410b` |
| 1 | t06 | docs | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.02142 | 28.7 s | 0 | `90fa3ead0c5342cf887b1730172c1339` |
| 1 | t07 | data | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.01333 | 7.8 s | 0 | `5a77d8901e0447b38b622d81eaeb7dfb` |
| 1 | t08 | data | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.01209 | 11.0 s | 0 | `83512835cec34b9ab8d0bf436f521469` |
| 1 | t09 | data | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.02291 | 32.0 s | 0 | `e92fc95422f04e289b12c231e14c3b5d` |
| 1 | t10 | code | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.01477 | 11.1 s | 0 | `f226cc5b19264f61ac7789fecfa2e2ab` |
| 1 | t11 | code | completed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.01679 | 15.7 s | 0 | `e7661b184b7441518b2e163fd7a4d1b0` |
| 1 | t12 | multi | failed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.05899 | 107.5 s | 4 | `5511867905a54561b0383bed89c6d233` |
| 1 | t16 | no_answer | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.00905 | 11.5 s | 0 | `45f00b3513f94551b22d15a4faa9e704` |
| 2 | t01 | docs | completed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.02324 | 27.2 s | 0 | `df377a7ffa53404fb93ab5f0f9f69f41` |
| 2 | t02 | docs | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.01730 | 26.2 s | 0 | `65ff909bc176491694a39090b168ab79` |
| 2 | t03 | docs | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.02879 | 49.0 s | 0 | `eca85ac12a474f99979ca0b9c7ad714e` |
| 2 | t04 | docs | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.02151 | 42.7 s | 0 | `95f4fe4a573d43ca8640516cfd330434` |
| 2 | t05 | docs | completed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.02406 | 30.8 s | 0 | `b02cb583a6dd41658aae0d74c3900c99` |
| 2 | t06 | docs | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.02182 | 33.4 s | 0 | `d3a992dc7f184586a47a50678e036602` |
| 2 | t07 | data | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.01308 | 7.4 s | 0 | `473d9f43953742cd837def6d27e7894e` |
| 2 | t08 | data | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.02556 | 26.9 s | 0 | `e51ec67438134a218aa2c48dd0b11dea` |
| 2 | t09 | data | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.02314 | 26.9 s | 0 | `6ff0632319e043a591574a9df89b05d5` |
| 2 | t10 | code | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.01496 | 11.6 s | 0 | `d32e2523aee246fd9e134b0e7916210c` |
| 2 | t11 | code | completed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.01657 | 17.2 s | 0 | `6185343be5f44df69478829c2f174a50` |
| 2 | t12 | multi | failed | fail | 1.000 | 1.000 | 0.000 | 0 | $0.02714 | 79.1 s | 4 | `11d68248dcf3404da162be86d9ce41f1` |
| 2 | t16 | no_answer | completed | pass | 1.000 | 1.000 | 0.000 | 0 | $0.01019 | 16.9 s | 0 | `1ac6c4d65b0c445aacaaca5137f6d2f6` |
