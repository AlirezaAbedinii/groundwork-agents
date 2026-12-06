# 0008. Agent tasks scored on their deliverables and their invocation log

Date: 2026-10-15. Status: accepted.

## Context

The agent service had tests but no measurement of how well it does real work. Its
runs are long, nondeterministic and multi-step: a supervisor plans subtasks, four
specialists call tools, a reviewer scores each deliverable and can send it back, and
some steps pause for a human's approval. A task can go wrong in its outcome (the
deliverable is wrong) or in its trajectory (the right answer reached with the wrong
tools, or none at all), and the two need separate measures. Long-term memory is per
user and feeds planning, so one task's run can change the next one's plan. And the
reviewer's provider policy (another provider than the specialists, or the same one)
is a design choice no one had measured.

## Decision

`eval/agent_eval.py` runs each task through the agent API, one at a time, and scores
two things separately:

- **The trajectory, from the invocation log** (`GET /traces/{id}/tools`): each task
  names the calls it needs (`must_call`, with argument subsets such as a file's path,
  and alternatives such as "`rag_search` or `rag_ask`" where either consults the
  docs), the tools it may also use, and the ones it must not. Must-call recall counts
  only successful calls; precision counts calls to named tools whatever their
  status; the error rate counts the rest. Tools that reach outside services are
  never required.
- **The outcome, from a rubric judge that sees only the deliverables.** A task's
  criteria name what they are about (a file the task writes, or the final answer),
  and the judge is given the final answer and the files' contents. The subtasks'
  own reports are shown only for a criterion that names neither: in a live check,
  a judge that could read a research note stating a fact credited a file that left
  it out. A task succeeds only if it completed and every critical criterion passed.

Runs are made comparable and bounded: every task runs under a fresh user per run,
policy and task, so no memories cross; the harness approves every approval the agent
asks for and counts it, up to 5 per task; it stops waiting at 600 s; a per-task
reserve is checked against a mandatory spending cap. The reviewer policy is one
setting (`REVIEWER_PROVIDER=cross|same`) and one restart, with the same tasks, judge
and harness for both.

## Consequences

- Outcome and trajectory disagree usefully: in the first runs most tasks failed on
  the outcome for reasons the log explains (a lookup planned for a specialist
  without the database tool, research reading snippets instead of asking).
- Approving every escalation measures the agent without a human in the loop, but an
  approved subtask escalation means "retry the same specialist", which can't succeed
  when the specialist lacks the tool. The cap turns those loops into a recorded
  `approval_limit` outcome at bounded cost.
- A task that times out keeps running inside the agent (there is no cancel
  endpoint), so its spend after the timeout isn't recorded.
- Rubrics that make every requested part critical are strict: a near miss fails.
  Non-critical criteria are reported as a pass rate.
- The records hold each task's definition, so the agent report re-scores for $0
  without the run or the task file, like the retrieval one.
- With one run per policy and a few dozen tasks, success rates can't separate the
  policies; the reviewer's scores, rework and escalation rates, and cost can.

## Alternatives

- **Judging the trajectory with an LLM as well.** The log already says which tools
  ran and how; a judge would add cost and noise to a question that has an exact
  answer.
- **Showing the judge every output.** Simpler, and measured worse: the judge credited
  deliverables with facts only an intermediate note stated.
- **A human approving escalations.** Faithful to production, but it makes runs slow,
  unrepeatable and dependent on who approves.
- **An isolated reviewer benchmark with planted flaws.** A cleaner test of the
  reviewer alone, but it doesn't show what the reviewer does to whole tasks; left as
  a follow-up.

## Addendum, 2026-11-13: scoring rules version 2

The scoring rules are now versioned. A run stamps each record with `scoring: 2`; a
record without the field is scored by version 1, the rules above, so a published
report re-scores exactly as it was published. `agent_eval score --scoring 2` scores
older records under the new rules for comparison, without a judge call. Version 2
adds three rules:

- **A criterion about a named file fails when the run never wrote that file at its
  exact path**, with the reasoning "the file was not written", and is not sent to
  the judge; when every criterion is decided this way, no judge call is made. This
  is stricter. A criterion that begins with a file's name is about that deliverable,
  and a judge shown the final answer or a file under another name can still credit
  it. Checking the invocation log for a successful `file_write` at that path is
  exact and free, so the judge is left only the questions that need reading.
- **A `code_exec` run that exits non-zero is a tool error.** This is stricter. The
  registry calls a code run successful whenever the sandbox ran it, so a script that
  raised counted as a success in the error rate. A call with no recorded exit code
  keeps the status rule.
- **A task's cost is recorded once its LLM-call count holds still**: equal on two
  polls 2 s apart, or after 10 s. This is more complete. The agent marks a task
  completed before it extracts memories from it, so costs fetched at that moment
  left out the memory step's call. The poll is a heuristic: a memory call slower
  than the poll interval can still be missed, and the 10 s bound keeps a busy agent
  from holding the run.

Version 2 changes no rubric and no judge prompt, and task success still requires
every critical criterion to pass.

## Addendum, 2026-11-15: held-out tasks

Ten tasks, t19 to t28, are marked `held_out: true`: 4 docs, 2 data, 1 code and 3
combined, the proportions of those categories among the first 18. They exist to test
changes made while iterating on the other tasks. A change that only fits the tasks it
was tuned on shows up as a gap between the two sets, and it can only show up if
nobody looked at the held-out tasks' runs while making it.

- **How they were written.** From the corpus files and the demo database's seed, never
  by running the agent or a model. Each fact was checked in the corpus file it comes
  from, and the data answers against the seed applied to PostgreSQL 16. The docs
  facts come from corpus pages the first 18 tasks don't use, and no request repeats
  their wording or file names. The demo schema has one table, so the data tasks query
  the same table as before, with other questions: the catalog's description of the
  table, and figures relative to each row instead of to the total.
- **Rubrics.** Three critical criteria per task, each a fact that can be checked in
  the deliverable; everything else asked for is non-critical and reported as a pass
  rate. Fewer critical parts make a near miss less likely to fail the whole task.
- **The run refuses them.** `agent_eval run` leaves held-out tasks out and says so,
  unless `--include-held-out` is given; naming one in `--ids` without the flag is an
  error, not a warning. A refusal fits because a held-out task run once during
  iteration is no longer held out, and nothing can undo that.
- **Records keep the flag.** It is part of each task's definition in the records, so
  a report can show the held-out tasks apart from the rest.

The first 18 tasks, their rubrics and the scoring rules are unchanged.

## Addendum, 2026-11-15: the never-run tasks are held out as well

t13 to t15, t17 and t18 are now marked `held_out: true` too. No published run includes
them, and they were already to be kept out of the runs that change the agent, but only
by each such run naming its tasks with `--ids`: one plain run would have used them up.
With the flag, a plain `agent_eval run` covers exactly the 13 tasks of the published
run, and the held-out set is 15 tasks: these five and t19 to t28, which keep their own
ids as the ten written to be held out. Only the flag changed; their requests and
rubrics are as before.

## Addendum, 2026-11-21: the agent's ceiling fits in the reserve

`--max-cost-usd` is checked against a
reserve (`--task-reserve-usd`, default $0.25) before each task starts, but nothing held
the task to the reserve: the agent's own per-task ceiling (`MAX_TASK_COST_USD`, ADR
0015) defaults to $0.50, so the last task admitted could take spending past the cap by
the difference. The agent's `/config` now reports `max_task_llm_calls` and
`max_task_cost_usd`, and on real models `agent_eval run` refuses a label whose
`max_task_cost_usd` is 0 (no ceiling) or above the reserve, before it records the
label. A task that times out is charged the larger of its recorded cost and the
reserve: there is no cancel endpoint, so it may go on spending up to its ceiling after
the harness moves on. Its record keeps the cost that was measured.

The run's limits, and which of them are hard:

- **The judge: hard.** Each judge call is checked at its worst case, the input estimate
  plus the whole output allowance, before it is made.
- **The agent: its per-task ceiling, at most the reserve. Not quite hard.** The agent
  checks a task's spend before each model call, so a call already in flight when the
  ceiling is reached can pass it by its own cost, and parallel subtasks can have
  several in flight. A task that ends is charged what it spent, so an overshoot counts
  before the next task's reserve is checked. Spending after a timeout is not measured;
  the reserve stands in for it.
- **`rag_ask`: not capped.** It spends in the RAG service, which has no per-task limit;
  the agent allows it 5 calls per task. Each call's `cost_usd` is added from the
  invocation log when the task ends.

So a run can pass `--max-cost-usd` only by calls in flight when a task reached its
ceiling and by `rag_ask` calls, those of the last task and of any task that timed out.

Since `/config` gained fields, a label begun before this change cannot be resumed: its
recorded config no longer matches.

## Addendum, 2026-11-21: a completed task's cost is read after its memory step

This replaces the rule of version 2's addendum that a task's cost is recorded once its
LLM-call count holds still, for completed tasks. That rule was a heuristic: the poll
could stop while the memory step's call was still running, and that call's cost was
then left out. The agent stores each span in Postgres when the span ends, and the
`deliver` span ends after the memory step. So for a task that completed, the harness
polls `GET /traces/{id}` until it holds the `deliver` span and then reads the costs
once. A failed span export is only logged, so the span may never appear: after 60 s
the count rule decides, as it does for every other outcome. Only a completed task has
run the memory step, so for the others the count rule has no late call to wait for; a
task that timed out is still running, and the reserve stands in for what it spends next.

## Addendum, 2026-11-26: scoring rules version 3, each criterion judged on its own subject

The judge prompt says a criterion that starts with a file's name is judged on that file
alone and one that starts with "The answer" on the final output alone, but version 2
showed every file to every criterion. A judge credits what it can see, whatever its
prompt says: the reason the subtasks' reports were already hidden. Shown a file, it
passed a criterion about the answer on the file's content, although the final output
only named the file. So the rule is now kept by what each call is shown, not only by
what the prompt says.

- **One call per subject.** A task's open criteria are grouped by what they are about.
  Criteria about the answer see the request and the final output. Criteria about a
  file see the request and that file. A file the run never wrote still fails its
  criteria without a call, as under version 2. Criteria about the work as a whole see
  what version 2 showed: the final output, every file and the subtasks' reports. Each
  call decides only the criteria it was asked about, so a verdict a call gives on a
  criterion it wasn't shown the subject of is dropped.
- **Cost.** Up to one call per subject instead of one per task, about $0.003 each with
  claude-haiku-4-5; a task whose criteria all name one subject still costs one call.
  Every call is checked against the budget before it is sent. A stop between calls
  leaves the task unjudged, and the calls already made are cached, so a resume pays
  only for the rest; the record's judge cost then leaves out the cached calls, which
  the run's cap has already counted.
- **Prompt version v3.** The user template has one slot for what the call is shown,
  each output in its own tag, so a call about one file has no empty block for the
  answer or the reports. The system prompt now says what is shown, and its rules are
  unchanged, so v3 differs from v2 only in what each call sees.
- **Versions.** `run` stamps new records `scoring: 3`. Records stamped 1 or 2 score
  exactly as before, and a resumed run judges such a record in one call, as its
  version did. `agent_eval score --scoring 3` refuses records collected under 1 or 2:
  isolation happens when the judge is called, so it can't be applied for $0. The
  scoring rules are otherwise version 2's.

The pilot of 2026-11-26 was judged under version 2, and two of its verdicts, t07 c1 and
t11 c5, passed criteria about the answer on files the final output only named. They are
recorded as judge errors and left as collected, not edited. Under version 3 the pilot's
t01 and t16 would be judged on the same inputs as before: t01's criteria all name its
one file, and t16 wrote no file.

## Addendum, 2026-12-03: repeated runs, results across them, and the task judge checked by a person

One run per task can't tell a task that passes from one that passes sometimes: models
sample, and the same task has gone both ways between runs. The task judge, unlike the
answer judge (ADR 0006), had never been compared with a person.

- **Passes.** `agent_eval run --repeat N` runs every task N times, pass by pass: each
  task once before the next pass starts. A cap that stops the run then leaves whole
  passes and a partial last one, not some tasks run twice beside others never run.
  Each record carries its `pass`. From the second pass on, a task runs under a user of
  its own (`eval-<run>-<label>-<task>-p<k>`), so memories from its earlier runs don't
  shape its plan. The label records N, and a resume must ask for the same N.
- **Two measures, over tasks.** A task passes in every run when it succeeded in each
  pass, and in at least one when it succeeded in any. Each is a share of tasks with a
  95 % Wilson interval, beside each pass's own share. The tasks between the two measures
  are listed as varied: that is the variance between runs. A task with no result in some
  pass (no record, or no verdict) is left out of both measures and named, so both are
  over the same tasks.
- **Dev and held-out apart.** Held-out tasks are never used to change the agent, so
  they are reported separately, and a gap between the two is reported as such.
- **Before and after.** `score --baseline <records>` compares task by task with an
  earlier run's records under the same label. Each pass is tested against the baseline
  with an exact McNemar test, which pairs each task's two results. The baseline ran
  once, so each pass is a like-for-like comparison. "Every run" of two is stricter
  than one run, and "at least one" is more lenient, so neither is tested. The report
  names both runs' scoring versions and says when they differ, since a task's change
  can then come from the rules.
- **The judge checked by a person.** `python -m dataset.grade --kind tasks` samples
  about 30 criterion verdicts from a run scored under version 3. The sample is
  stratified by task category and the judge's verdict, with a fixed seed, so both
  verdicts appear in the run's proportions. The person sees what the judge saw for that
  criterion: the request, the criterion and only the outputs it is about. They don't see
  the verdict, the reasoning, the label or whether the criterion is critical. Criteria
  the rules decided without the judge are never sampled. Each grade is stored in
  `golden/task_grades.jsonl` with the agent task id of the run it was given for, and
  `score` joins on that id. The report gives raw agreement with its interval, the
  confusion counts, Cohen's κ and every disagreement. Version 1 and 2 runs aren't graded
  this way, since one call there saw every output.
- **Published reports.** None of these sections appears in the report of a single-pass
  run without held-out tasks or a baseline, nor agreement for records under versions 1
  and 2. So the published run re-scores byte for byte.

## Addendum, 2026-12-06: model graders, named as such

A grader of the task judge's verdicts may be a model instead of a person. Its grades say
so, and the report keeps each grader apart.

- **Grades name their grader.** A grade may carry `grader`, a name, and `grader_kind`,
  "person" or "model". A grade without them is a person's, as `dataset.grade` writes
  it. A grader keeps one kind, and `score` refuses an unknown kind or a grader given two.
- **Each grader apart.** `score` joins each grader's grades with the verdicts as before:
  by agent task id and criterion, the latest grade winning. For each grader it reports
  raw agreement with its interval, Cohen's κ, the two kinds of disagreement, and every
  disagreement. Two or more graders are also compared with each other, pair by pair, on
  the verdicts both graded.
- **Named in the report.** The section's title says who graded: a person, people, model
  graders, or both. When any grader is a model, the report says that a model grader is
  not a person, and can make the judge's mistakes, more so a model from the judge's
  provider. A model grader is given the same blind view as a person: the request, the
  criterion and the outputs it is about.

## Addendum, 2026-12-06: the second published run

The run of 2026-12-03 repeats the 13 dev tasks of the first published run twice, pass by
pass, under the `cross` policy and scoring version 3, against the agent at `b056ad2`. Its
report and records are in `eval/reports/agent-2026-12-03/`.

- **What is published.** The 26 runs of the 13 dev tasks, scored with the first published
  run as the baseline (`--baseline reports/agent-records.jsonl`). The run also covered the
  held-out tasks; their results aren't published with this report.
- **The judge's check.** Two model graders graded a blind sample of 30 of the run's
  verdicts, stratified by category and the judge's verdict. Their grades of the 18
  verdicts on these tasks are beside the records, in `model-grades.jsonl`, each naming
  its model.
- **Re-scored for $0.** `make eval-score` re-scores the run from its records, with the
  baseline and the grades, byte for byte.
- **Before and after under different rules.** The first run was scored under version 1
  and this one under version 3, so part of a task's change can come from the rules. A task
  that doesn't complete fails under every version, and 3 of the 7 tasks that failed before
  and now pass in every run (t07, t08, t09) didn't complete in the first run.
