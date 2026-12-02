# 0019. Required files are checked before delivery, and synthesis adds nothing

Date: 2026-11-17. Status: accepted.

## Context

A request that asks for a file names it in prose ("Save it as `notes.md`"). The plan
carried that name only inside a subtask's description, and nothing after the subtask
checked that the file existed. A task could complete with the file missing, saved under
another name, or only described in the final answer, and the run reported success.

Synthesis had the opposite problem. Its prompt passed the subtask outputs and asked for
the final deliverable, with nothing to stop the model adding its own material. A subtask
that found the documentation silent on a question could be followed by a final answer
that answered it anyway, with a value or a command no tool had returned.

## Decision

- **Deliverables in the plan.** `ExecutionPlan.deliverables` lists each file the task
  must deliver as `{path, producer}`: the path exactly as the request gives it, and the
  id of the subtask that writes it. Validation requires unique paths and a producer that
  is a subtask of the plan. The planner's prompt asks for every file the task asks to be
  saved or written.
- **The plan lint checks them.** Each producer's specialist must own `file_write`, and
  the producer must list it in its tools. Every file the request asks to save must be
  listed. The lint finds those with a conservative scan of the request
  (`requested_files`): a back-quoted name with a short extension, after "save", "saves",
  "saved" or "saving", either at once or after a short object ending in "as", "to", "in"
  or "into", within one sentence. A bare "as" does not count, so an input file mentioned
  as "such as `pyproject.toml`" is not taken for a deliverable. A test runs the scan on
  every request in the agent evaluation's task file: each yields exactly the file the
  task requires, or nothing.
- **A verify step after synthesis.** For each deliverable, the task's invocation log
  must hold a successful `file_write` whose `path` argument is exactly the deliverable's
  path, character for character, as the evaluation's own file check requires. Any
  subtask's write counts, and files written under other names do not matter. If one is
  missing, its producer runs once more with feedback naming the path ("Required file not
  written: `notes.md`. Call file_write with exactly that path …"), and the outputs are
  synthesized again. That attempt is granted the way an approval grants one (ADR 0015):
  the allowance rises by exactly one and the counters stay as they are. It happens only
  when the producer is below `MAX_SUBTASK_ATTEMPTS`, has not been sent back for a file
  before, and its output is not a human's take-over. Otherwise, or if the file is still
  missing after that attempt, the task ends `failed` with an error naming every missing
  file and why its producer was not run again. Nothing is delivered then.
- **Synthesis from a manifest.** The synthesis prompt lists each subtask with its
  specialist and description, the outcome of each tool call it made (read from the
  invocation log, with `file_write`'s path), and what it reported, followed by the
  deliverables, each marked written or not. Its rules are to use only those reports and
  add no fact, number, command, setting, example or recommendation; to say "the
  documentation does not cover this" wherever a subtask reports something as
  undocumented, and give no other answer to it; to name each deliverable by its exact
  path and call it written only if it is; and to say which part of the task the reports
  leave undone.
- **Switches.** The lint's deliverable checks and the verify step are rules version 3
  (`check_deliverables`, ADR 0018), so a task created earlier replays and resumes
  without them. `VERIFY_DELIVERABLES=false` turns the verify step off for a deployment
  without touching the lint.

## Consequences

- With the check on, no task whose plan lists a deliverable completes without a
  successful write at that exact path.
- The check covers only the files the plan lists. A planner can still leave out a file
  the request names without back-quotes or without "save"; the scan is a cross-check
  that catches the common phrasing, not a guarantee.
- The check is for presence, not content. Whether the file says the right things is
  still the reviewer's and the evaluation's to judge.
- A corrective attempt costs one specialist run, one review and one more synthesis
  call. It happens at most once per producer, inside the attempt cap and the per-task
  ceilings.
- Subtasks that depend on the producer are not run again; they already completed with
  its earlier output.
- A human who takes over a producer supplies text, not files. If that producer's file
  was not written by an earlier attempt, the task fails naming it.
- Grounding is by instruction: nothing compares the final text against the reports. The
  manifest does mark a missing file as not written, so the answer has no reason to
  claim it.
- A one-subtask plan still skips synthesis; the verify step runs after it the same way,
  and after a corrective attempt the new output is the deliverable.
- The verify step is a new span (`verify`, kind `verification`) with the deliverables
  and the missing paths.

## Alternatives

- **Check files only in the evaluation.** The evaluation would score the miss, but the
  user would still receive a completed task without the file.
- **Have the verify step write the file itself,** from the final answer. The file would
  then hold text no reviewer saw, and the verify step would become a producer.
- **Normalise paths,** so that `./notes.md` or `docs/notes.md` counts for `notes.md`.
  The request and the evaluation ask for the exact name, and one corrective attempt
  fixes the name cheaply.
- **Fail at once, without a corrective attempt.** A wrong name or a forgotten write is
  a common slip, and the feedback that fixes it is precise.
- **A broader scan:** any back-quoted file name, or one after a bare "as". It picks up
  input files, and a false positive makes the planner promise a file nobody asked for,
  which the verify step would then require.
- **A model check of the final answer against the reports.** It costs a call per task
  and is not deterministic; it is left out of this change.

## Addendum (2026-11-26): only the files the request names, and an answer that states the results

### Context

The lint required every file the scan found, but refused no other. A planner could add
a file the request never asked for, such as a text file holding a result. Synthesis rule
3 then named that file, and the answer pointed the user to it instead of stating the
result. The verify step treated the extra file as required, so a producer that saved
it under another name was sent back to write a file nobody had asked for.

### Decision

- **A deliverable must be named in the request.** Its path must occur in the request
  literally, as a whole name: not inside a longer one (`notes.md` is not named by
  `old_notes.md`, `docs/notes.md` or `notes.md.bak`), and with the same case. Any
  phrasing counts, quoted or not. The check is not equality with the scan, which finds
  only back-quoted names after "save" and so misses requests such as "Put it in
  `notes.md`". The scan's rule stands: every file it finds must be listed.
- **A plan without such a deliverable writes no file.** No subtask lists `file_write`.
  This check stands aside when the scan finds a file the request asks to save, because
  the plan is then told to list that file, which needs `file_write`. A plan whose only
  deliverable is unnamed gets both findings at once, so its one retry can drop the file
  and the tool together.
- **The planner is told the same.** Rule 7 lists each file the task names and asks to be
  saved or written, and no other. If the task names none, the plan has no deliverables
  and no `file_write`: each subtask reports its results, and the final answer states
  them.
- **With no file, the answer delivers the results.** When the plan lists no
  deliverable, synthesis rule 3 tells it to state each result the task asks for
  (values, lists, code) in full, as the reports give it, and never to refer the user to
  a file instead. Rules 1 and 2 come first and still apply, so an answer adds nothing a
  report did not give, and says "the documentation does not cover this" where a report
  found the documentation silent. A plan with deliverables gets the prompt it had
  before.
- **Switch.** The two lint checks are rules version 5 (`only_requested_files`, ADR
  0018). The planner's rule and the synthesis rule are prompt text, which ADR 0018 does
  not version.

### Consequences

- A request that names a file in another form than its path, such as "a Markdown file
  called notes", gets no file: a plan that lists one is refused, and the answer holds
  the content. Accepting other forms would be a separate decision.
- A request that names an input file lets the plan list it as a deliverable. The name
  alone does not tell an input from an output. The verify step would then require a
  write at that path.
- Specialists keep the tools they own. A specialist with `file_write` can still save a
  file the plan does not list. Nothing checks that file, and synthesis is told not to
  point to it.
- A one-subtask plan still skips synthesis. Its reviewed output is the answer, so the
  synthesis rule does not apply to it.
- Grounding is still by instruction. Nothing checks that the answer contains the
  results.

### Alternatives

- **Equality with the scan.** This would refuse legitimate files that the scan misses.
- **A plain substring match.** This would accept `notes.md` for a request that names
  `docs/notes.md`. The verify step would then require a path the request does not
  give.
- **Take `file_write` from the specialists when no file is asked for.** This would
  change what each specialist owns, which the registry sets per deployment, not per
  task. The lint has the same effect at plan time.
- **The synthesis rule alone.** The extra file would still be planned, written and
  verified, at the cost of a write and sometimes a corrective round.

## Addendum (2026-12-02): a one-subtask answer states the results

### Context

Under rules version 2 and later (ADR 0017), a plan of one subtask skips synthesis: the
subtask's reviewed output is the answer. The addendum of 2026-11-26 gave synthesis a rule
for plans with no file (state each result in full, never refer the user to a file), and
noted that the rule does not reach this path. Since rules version 6 refuses a plan that
splits one specialist's work, most requests take this path. The specialist was shown its
subtask and the expected format, not that its reply would go to the user as it stands. A
reply could report the values a request asks for and leave out code the request also asks
to see, and nothing after it would add the code.

### Decision

- **The specialist is told when its reply is the answer.** When the plan has one subtask
  and lists no deliverable, under rules that deliver that subtask's output directly
  (`deliver_single_output`), each payload of the wave says so (`delivered_as_answer`).
  The specialist's task prompt then adds a rule after the expected format: its reply goes
  to the user as written, and no file is delivered; it states in full each result the
  request asks for (values, lists, code), taken from its tool calls and their results,
  and never refers the user to a file instead.
- **A gap stays a gap.** The same rule says that where the tools gave nothing for
  something the request asks for, the reply says so plainly and never fills the gap from
  the model's own knowledge, as synthesis rules 1 and 2 do for its answer.
- **Delivery is unchanged.** The output still reaches the user without synthesis, and no
  model call is added.
- **Switch.** None. The flag follows `deliver_single_output` (ADR 0018), and the rule is
  prompt text, which ADR 0018 does not version. A wave dispatched before the flag
  existed runs without the rule.

### Consequences

- A plan of several subtasks, or one with a file to deliver, gets the prompt it had
  before, byte for byte.
- A one-subtask plan with a file still gets no rule from synthesis: its reply is the
  answer, without synthesis rule 3's instruction to name each file by its exact path.
- The rule is an instruction. Nothing checks that the reply holds each result, and the
  reviewer judges the subtask as before.

### Alternatives

- **Synthesize every plan with no file.** Synthesis already holds the rule. But it would
  add a call to the supervisor's larger model for each such task, and rewrite an output
  the reviewer has already passed.
- **Also tell the reviewer that the output is the answer**, so that an omission scores
  below the threshold. That would change two steps of the same path at once, and make
  review stricter for every request that takes it. The specialist's rule comes first.
- **A rules version for the rule.** ADR 0018 versions a change to which model calls
  happen or what is delivered. This changes neither.
