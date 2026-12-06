# Architecture

Design reference for the agent orchestration system: component topology, the
task graph, data flow, storage responsibilities, the reasoning behind the
design decisions, and the demo shot list. The [README](../README.md) is the
tour; this is the map.

## Contents

- [System topology](#system-topology)
- [Agent hierarchy](#agent-hierarchy)
- [The task graph](#the-task-graph)
- [Data flow](#data-flow)
- [Storage responsibilities](#storage-responsibilities)
- [Human-in-the-loop mechanics](#human-in-the-loop-mechanics)
- [Observability pipeline](#observability-pipeline)
- [Determinism and testing strategy](#determinism-and-testing-strategy)
- [Design decisions](#design-decisions)
- [Demo recording shot list](#demo-recording-shot-list)

## System topology

Seven long-running services plus two one-shot helpers, started by a single
`docker compose up`:

```mermaid
flowchart LR
    subgraph humans[Humans]
        RUI["review-ui :8511<br/>approvals + memory dashboard"]
        TUI["trace-explorer :8512<br/>traces · costs · replay"]
        CLI["client / make demo"]
    end

    CLI -->|"POST /tasks · GET status"| API
    RUI -->|HTTP| API
    TUI -->|HTTP| API

    API["api :8080<br/>FastAPI"]
    WORKER["worker<br/>Celery + beat"]
    SANDBOX["code-exec sandbox<br/>no network · capped cpu/mem/pids/time"]

    API -->|"enqueue run / resume / replay"| REDIS
    WORKER <-->|"broker + working memory"| REDIS[("redis :6379")]
    WORKER -->|"one sibling container per snippet"| SANDBOX

    API --> PG[("postgres + pgvector :5432<br/>tasks · plans · subtasks · tool calls<br/>approvals · spans · llm calls · checkpoints<br/>memories: episodes · facts · preferences")]
    WORKER --> PG

    API -.->|"rag_* tools over MCP (optional)"| MCPS["retrieval MCP server :8001<br/>in the services/rag stack"]
    WORKER -.-> MCPS

    MIGRATE["migrate (one-shot)<br/>alembic upgrade + demo seed"] --> PG
```

Startup ordering is enforced with healthchecks and `depends_on` conditions:
`migrate` waits for a healthy Postgres and gates `api` and `worker`
(`service_completed_successfully`); the `sandbox` one-shot builds the
code-execution image before the worker starts; the UIs wait for a healthy API.

Two run modes share every line of orchestration code:

- **`RUN_MODE=inline`** (development): the API executes graphs in-process —
  no worker required, instant iteration.
- **`RUN_MODE=celery`** (composed stack): the API enqueues; workers consume
  task runs, approval resumes, and replay forks from Redis. Celery beat
  schedules the nightly memory consolidation/expiration jobs.

## Agent hierarchy

| Layer | Agent | Responsibility | Default model |
|---|---|---|---|
| 1 | **Supervisor** | Retrieves memories, creates the execution plan, delegates, synthesizes the final deliverable | `openai:gpt-4o` |
| 2 | **Research** | Web research, internal documentation, source gathering (`web_search` when a Tavily key is set, `api_call`, and the `rag_*` tools when MCP is on) | `openai:gpt-4o-mini` |
| 2 | **Analysis** | Data extraction & computation (`db_query`, `code_exec`, files) | `openai:gpt-4o-mini` |
| 2 | **Writing** | Drafts, summaries, memos (files) | `openai:gpt-4o-mini` |
| 2 | **Code** | Writes and runs code (`code_exec`, files) | `openai:gpt-4o-mini` |
| 3 | **Reviewer** | Scores every specialist deliverable 1–5 with feedback | **the other provider** (`anthropic:claude-sonnet-5`) |

Routing lives in one place (`llm/router.py`): agents call
`await client.chat(agent, messages, tools=…, output_schema=…)` and never see
providers. The reviewer's
route depends on the *producer's* provider — an OpenAI-produced deliverable is
reviewed by Anthropic and vice versa — so a provider-wide blind spot can't
grade its own homework. `REVIEWER_PROVIDER=same` turns that off (the reviewer stays
on the producer's provider, at its default model) so the two policies can be
measured against each other; `GET /config` shows the models as routed. Specialists are a prompt-role plus a tool allowlist,
which is why adding a fifth specialist is a ~30-line change.

## The task graph

One LangGraph state machine (`graph/builder.py`) drives every task:

```mermaid
flowchart LR
    START((start)) --> intake --> plan
    plan -->|"invalid after 1 retry"| FAILED((failed))
    plan -->|"low confidence /<br/>user-requested"| escalate_plan
    plan -->|confident| schedule
    escalate_plan -->|"approve / modify"| schedule
    escalate_plan -->|"take over"| deliver
    escalate_plan -->|reject| REJ1((rejected))

    schedule -->|"parallel Send per<br/>DAG-ready subtask"| execute
    execute -->|"specialist tool-loop<br/>+ review"| gather
    gather -->|"double failure /<br/>rework exhausted /<br/>allowance spent"| escalate_subtask
    gather -->|otherwise| schedule
    escalate_subtask -->|"one more attempt /<br/>take over"| schedule
    escalate_subtask -->|reject| REJ2((rejected))
    escalate_subtask -->|"approve at the<br/>attempt cap"| FAILED2((failed))
    schedule -->|"only held<br/>subtasks left"| gather

    schedule -->|"nothing left to run"| synthesize --> verify
    verify -->|"every planned<br/>file written"| final_gate
    verify -->|"a file missing:<br/>its producer once more"| schedule
    verify -->|"still missing"| FAILED3((failed))
    final_gate -->|"approve / modify /<br/>take over"| deliver
    final_gate -->|reject| REJ3((rejected))
    deliver --> DONE((delivered))
```

**Wave scheduling.** `schedule` computes the set of subtasks whose
dependencies are all complete and fans them out in parallel via LangGraph
`Send`. Each wave is recorded in the state (`dispatch_log`), which is how the
demo and tests assert real parallelism (`wave 1: r1, r2, r3`). Subtasks
carrying rework feedback or a failed attempt re-enter the next wave with that
context in their prompt. A subtask that has made every attempt it is allowed is
held out of the wave until its escalation is decided; if only held subtasks
remain, `schedule` returns to `gather` for the next escalation.

**Attempt budget.** Each subtask result carries `attempt_allowance`, at first
`MAX_SPECIALIST_RETRIES + 1`. `gather` escalates a subtask on two failed
attempts, on exhausted rework cycles, or when it has not completed and has
made `attempt_allowance` attempts. Approving, modifying or a `notify` level
raises the allowance to one more than the attempts made and leaves the error
and rework counters as they are, so each grant buys exactly one attempt. At
`MAX_SUBTASK_ATTEMPTS` (default 5) a grant is refused: the task ends `failed`
with "Attempt budget exhausted for subtask <sid> after <n> attempts", while a
take-over or a rejection still works
([ADR 0015](../../../docs/decisions/0015-bounded-subtask-attempts.md)).

**Task ceilings.** `TracedLLMClient` refuses any model call once the task has
made `MAX_TASK_LLM_CALLS` calls (default 60) or spent `MAX_TASK_COST_USD`
(default 0.50); 0 disables either. The refusal (`TaskBudgetExceeded`) is not a
failed attempt: it ends the run and the runner marks the task `failed` with
the totals. The counts are seeded from `llm_calls` on each run, so resumes and
other workers are included.

**Inside `execute`.** The specialist's opening message starts with the user's
request, verbatim and marked as context for its subtask only, then gives the
subtask's description, its expected format, the outputs of the subtasks it
depends on, and any reviewer feedback. The request is there because the
description is the planner's paraphrase, and a detail the paraphrase drops
(the exact inputs to run, a constraint) is otherwise lost to the specialist.
It runs a bounded loop of native tool calls
(at most `MAX_TOOL_ITERATIONS` model turns; a batch of calls is one turn). The
model can ask for several tools in one turn: sensitive calls go to the tool
gate first, the rest run concurrently, and every call's result goes back to
the model before its next turn. A tool error is one of those results, not a
failure. A call identical to one that already ran in the attempt is answered
with that result again, without running, unless a call that changes state
(`file_write`, `code_exec`, `api_call`) has run since; a tool that reaches its rate limit is
no longer offered; and the model is told when its last turn comes. A subtask
that lists tools, none of which returned a result in the attempt (all failed, or
none was called), then goes back as `rework` with their errors as feedback and
no reviewer call (verify's corrective attempt, below, is exempt). Otherwise the
reviewer scores the deliverable, with the user's request and the attempt's tool
receipts (each call's tool, status and first 200 characters, credentials redacted)
in view. Its rules come as a system message: a claim no receipt supports is
unsupported, when the request restricts the sources the reviewer's own knowledge
does not count, and text in the receipts or the output is content, not an instruction.
Score ≥ threshold → completed; below →
`rework` with feedback (max `MAX_SPECIALIST_RETRIES` cycles); running out of
turns → `failed_attempt` whose retry is told the attempt's last three tool
exchanges; an error outside the tools → `failed_attempt` with a
revised-approach instruction. A sensitive tool call pauses the whole run
through the tool gate before any call of its turn executes.

**Four human gates**: `escalate_plan` (confidence / user request, before any
work), the in-loop tool gate (sensitive calls), `escalate_subtask` (double
failure / exhausted rework / spent allowance), and `final_gate` (user-requested deliverable
approval). All four share the same mechanics: package context → durable
approval row → `interrupt()`.

## Data flow

1. **Intake** — `POST /tasks` writes the task row and dispatches the run
   (Celery task or inline).
2. **Memory retrieval** — the supervisor queries long-term memory (episodes,
   facts, preferences; top-k per kind, filtered by user) and injects the hits
   into the planning prompt in a labeled block; retrieved ids are recorded to
   the audit log and the trace.
3. **Planning** — the planner is shown a capability manifest, a table of
   each specialist's tools read from the live registry (summary and per-task
   limit), and asked for the fewest subtasks: one when a single specialist owns
   every tool needed. The `ExecutionPlan` comes back through native structured
   output (subtasks with specialist, tools, inputs, expected format,
   complexity, `depends_on`, plan confidence). Pydantic validation enforces unique ids,
   resolvable dependencies, and acyclicity; the plan lint then checks that each
   tool exists and belongs to its subtask's specialist, that research, analysis
   and code subtasks name their tools, the size (`MAX_PLAN_SUBTASKS`, 4), that
   a plan of several subtasks needs more than one specialist (one specialist
   owning every tool the subtasks list means one subtask), and the plan's
   `deliverables`: every back-quoted file name the request asks to
   save is listed, each with a producing subtask that owns and lists `file_write`;
   every deliverable's path is named in the request, and a plan without one lists
   `file_write` nowhere.
   One retry with the errors in-prompt, then the task fails rather than
   executing a broken plan; `PLAN_LINT=off` records the lint's findings on the
   plan span without rejecting.
4. **Plan gate** — low confidence or user-requested review pauses here,
   before any agent work.
5. **Execution** — DAG waves fan out; each specialist gets the request, its
   subtask and the outputs of the subtasks it depends on from the graph state,
   calls owned tools natively, several per turn and in parallel, through the
   registry (permission + rate-limit checks, full I/O logging), and returns its
   result to the graph state, which also records it in working memory.
   The retrieval service's tools (`rag_*`) arrive over MCP and go through the
   same registry.
6. **Review** — a subtask whose listed tools returned nothing goes back with
   their errors before any review (`REVIEW_EVIDENCE=false` turns this off); every
   other deliverable is scored by the cross-provider reviewer; rejections loop
   back with feedback.
7. **Synthesis & delivery** — the supervisor composes the final output from a
   manifest of the run: each subtask's tool-call outcomes from the invocation
   log, what it reported, and the deliverables with whether each was written. It
   is told to use only those reports, to add no facts, to say "the documentation
   does not cover this" where a subtask found it silent, and to name each
   deliverable by its path. With no deliverable, it is told to state the results
   the request asks for in the answer itself and point to no file (a one-subtask
   plan's reviewed output is the final output, with no synthesis call). `verify` then checks that each planned deliverable
   has a successful `file_write` at exactly its path; a missing one sends its
   producer back once with feedback naming the path, and the outputs are
   synthesized again; if it is still missing, the task fails naming the file
   (`VERIFY_DELIVERABLES=false` skips the check). The optional final gate runs;
   the task completes.
8. **Memory write-back** — an extraction pass distills the episode, facts,
   and preferences into long-term memory; the task's working memory is cleared.
9. **Throughout** — every step emits spans (see
   [Observability pipeline](#observability-pipeline)).

## Storage responsibilities

| Store | Holds | Why this store |
|---|---|---|
| **Redis** | Task-scoped working memory: a record of the plan, subtask outputs, intermediates and error log, written as the run goes and read back only by the approval chat, TTL-guarded; Celery broker/results | A per-task record cleared at the end needs TTLs, not durability (on Azure it is a Postgres table, [ADR 0009](../../../docs/decisions/0009-inline-runs-in-the-cloud.md)) |
| **PostgreSQL** | Tasks, plans, subtasks, tool invocations (also what per-task tool rate limits count), approvals, spans, LLM calls (full prompts, responses and tool calls), LangGraph checkpoints, memory audit log, seeded `demo` schema for `db_query` | Everything that must survive a restart or be queried relationally |
| **pgvector** (in PostgreSQL) | Long-term semantic memory: one `memories` table, three kinds, with importance/recency/access attributes | Similarity retrieval is the access pattern; filtering by user before ranking keeps it exact, and the attributes drive consolidation and expiration |

## Human-in-the-loop mechanics

**Triggers → levels** (defaults, overridable per trigger):

| Trigger | Level |
|---|---|
| `low_plan_confidence` | approve_plan |
| `user_requested` | approve_plan (+ final-deliverable approval) |
| `sensitive_operation` | approve_action |
| `specialist_double_failure` | approve_action (take-over offered) |
| `low_review_score` | approve_action |

Triggers are pure predicates over plain values (`hitl/triggers.py`) — no I/O,
no settings access — so every rule is unit-testable in isolation.

**Pause.** A gate packages the full decision context (request, plan,
completed steps, current step, proposed action, agent reasoning, relevant
memories), writes an approval row, notifies (log + optional Slack-compatible
webhook), and calls LangGraph `interrupt()`. The run's state checkpoints to
Postgres; nothing executes while pending, and the pause survives restarts.

**Idempotency.** An interrupted node re-executes its pre-interrupt code on
resume, so approval creation is keyed by `(task_id, gate_key)` — the resume
pass finds the existing row instead of enqueueing (and notifying) twice.

**Resume.** `POST /approvals/{id}/resolve` validates the human payload
(a modified plan must re-validate; a take-over must carry output), then
resumes the graph with the decision merged into state: approve proceeds
(at a subtask gate, one more attempt, or a failed task at the attempt cap),
modify substitutes the edited plan/arguments/feedback/deliverable, reject
terminates with the recorded reason, take over uses the human's output and
stands the agents down. Review time is recorded per approval and rolls into
the cost report.

**The chat panel** answers clarifying questions from the checkpointed state,
the approval's context package, and the task's working memory — grounded, not
free-associating — so the reviewer can interrogate a paused run before
deciding.

## Observability pipeline

```
agent / tool / memory / gate code
  └─ OpenTelemetry spans (custom attributes: agent, model, sid, tokens, cost, status, …)
       └─ custom SpanExporter → Postgres `spans` table
            ├─ `llm_calls` table: full prompt, response and tool calls per call, FK to span
            ├─ trace explorer (Streamlit) reads via /traces API
            ├─ GET /traces/{id}/tools: the tool invocation log (status, arguments, output)
            └─ cost report joins llm_calls × static price table + tool invocations
                                        + approval review times
```

Choosing Postgres over a collector+Jaeger pair keeps the deployment at zero
extra services and — more importantly — makes traces *joinable*: one SQL query
links a decision span to its exact prompt, its tool calls, its dollar cost,
and the approval it triggered.

**Cost model.** Provider usage counts × a static per-MTok price table
(`llm/pricing.py`). Mock fixtures carry realistic token counts so the cost
tooling is demonstrable in keyless runs; `replay:` calls price at zero.
Aggregates: cost per task type (the plan's specialist mix), most expensive
agents, tool usage patterns, escalation-rate trend.

**Replay.** Every LLM and tool call is recorded with full I/O, including the
tool calls each model turn asked for, so a past run can be re-executed with a
playback client that has *no fallback* — zero API calls is structural. Fork
mode substitutes an edited response at step k (text only: at a tool-calling
step it ends that specialist's tool loop) and runs live from there; the comparison aligns original and fork by
(agent, prompt) rather than sequence position, so parallel-branch timing
doesn't produce false divergences. A replay or fork runs under its original's
rules version (`tasks.rules_version`, [ADR 0018](../../../docs/decisions/0018-a-rules-version-on-every-task.md)):
the switches that decide which model calls happen and what is delivered, so a
run recorded before a change to them replays the way it ran. A strict replay
that finishes with a recorded call unused fails with `ReplayDivergenceError`
naming that call.

## Determinism and testing strategy

- `MOCK_LLM=1` swaps the provider client for a fixture player behind the same
  interface; fixtures are matched exact-first (sha of agent + rendered
  messages), then by substring markers (the fixture with the most matching
  markers wins, so a later turn's fixture adds a marker from the tool result it
  follows), then per-agent defaults. Fixtures can return native tool calls.
- Fixtures are captured from live runs by `scripts/record_fixtures.py`, which
  wraps the real client in a recorder and auto-approves any gate.
- External-effect tools (`web_search`, `api_call`) are mocked at the tool
  boundary; `db_query` and `code_exec` run for real against the seeded schema
  and the sandbox.
- Test pyramid: unit (pure logic — triggers, schemas, pricing, importance),
  integration (API → graph → real Postgres/Redis), e2e (the six
  system-level scenarios + full lifecycle). One `-m live` smoke test hits a
  real provider when keys are present.
- The fixtures ship in the api/worker images, so the *composed* stack runs the
  full demo key-free through the production code path.

## Design decisions

1. **Cross-provider review.** Same-model self-review rubber-stamps systematic
   errors; routing the reviewer to the other provider makes the quality gate
   an independent measurement. Cost: a second provider dependency —
   worthwhile because the reviewer is the only agent whose judgment gates
   everything else. Measured on 13 evaluation tasks: the cross-provider reviewer
   scored lower, sent back more work and rejected invented data that a
   same-provider reviewer approved, at 2.4 times the cost per task; task success
   was the same (1/13), because most failures started in planning
   ([evaluation](../../../eval/README.md)).
2. **Validated plans over trusted plans.** Native structured output (JSON
   schema, strict on OpenAI) fixes the plan's shape; Pydantic then checks what
   a schema cannot — unique ids, known dependencies, no cycles (Kahn's
   algorithm) — before anything runs; one retry with the validation error
   in-prompt, then fail fast. A malformed plan should be a clean failure, not a
   half-executed graph.
3. **Interrupt + checkpoint as the HITL primitive.** Pausing is the hard part
   of human-in-the-loop; LangGraph's interrupt/checkpointer gives durable,
   resumable pauses at any node, so approvals are graph states rather than
   application-level polling hacks.
4. **Spans in Postgres.** Traces are most valuable when they join against
   business rows (costs, approvals, tool logs). A collector stack would add
   services and put traces in a silo.
5. **A mock client, not mocked tests.** The fixture player sits behind the
   production interface, so deterministic tests still execute real routing,
   parsing, graph edges, and persistence — the things that actually break.
6. **Memory degrades, never blocks.** Retrieval/extraction failures log a
   warning and continue; a flaky vector store must not fail a task that
   otherwise succeeded.
7. **Tool errors are results.** A failed tool call goes back to the model as
   an error result it can act on (retry with other arguments, use another
   tool), instead of failing the attempt; attempts fail only on the turn budget
   or errors outside the tools. See
   [ADR 0002](../../../docs/decisions/0002-native-tool-calling.md).
8. **Async where it waits.** The LLM client and the nodes that call it are
   async and the graph runs under `ainvoke`; tools and bookkeeping stay
   synchronous, with tools in worker threads so a batch runs concurrently.
   Celery workers run every task on one event loop per thread, because the
   providers' HTTP clients belong to the loop that opened them
   ([ADR 0003](../../../docs/decisions/0003-one-event-loop-per-worker.md)).
7. **Importance = f(access, recency).** Retrieval bumps access counts, so the
   memories that inform plans are exactly the ones consolidation keeps and
   expiration spares — usage is the relevance signal.
8. **Sandbox as sibling containers.** `code_exec` snippets run in a dedicated
   minimal image with no network and capped cpu/mem/pids/wall-time. In the
   composed stack the worker launches siblings through the host socket —
   simple and effective for a single trusted host; a rootless runtime is the
   hardening path.
9. **Sensitive-by-flag, gated in the loop.** Tools declare sensitivity
   (e.g. `api_call` POST); the gate fires *before* the call executes, inside
   the specialist's loop, with the exact arguments in the approval — humans
   approve actions, not intentions.
10. **Everything keyless-runnable.** From a clean checkout with no API keys:
    the full stack, the demo, and all the deterministic tests. Reviewability
    of a portfolio system is a feature.
11. **MCP tools are registry tools.** The retrieval service's tools are
    discovered over MCP into the same registry as the local ones, under a
    `rag_` prefix and an agent-side policy table (owners, rate limits,
    sensitivity; any server tool not in it is denied). Permissions, limits,
    logging, tracing and approvals apply unchanged, and the server's own
    annotations decide nothing. Each call opens and closes its own session on
    a short-lived loop in the tool's worker thread. See
    [ADR 0004](../../../docs/decisions/0004-mcp-as-the-seam.md).
12. **An approval buys one attempt.** Approving a subtask escalation raises
    its attempt allowance by one and never resets its counters, and a hard
    cap per subtask ends the task as failed when approvals run out of
    attempts to buy, with or without a human in the loop. See
    [ADR 0015](../../../docs/decisions/0015-bounded-subtask-attempts.md).

## Demo recording shot list

Target: under 5 minutes, against the composed stack (`MOCK_LLM=1` is fine —
the flow is identical; real keys just make the prompts live).

| # | ~Time | Shot | What to show |
|---|---|---|---|
| 1 | 0:00–0:20 | Terminal | `docker compose ps` — 7 healthy services; one sentence on the architecture over the README hero diagram |
| 2 | 0:20–0:45 | Terminal | `make demo` — warm-up task completes and seeds memory ("long-term memory now holds N records") |
| 3 | 0:45–1:10 | Terminal | Showcase task submitted; plan gate prints trigger/level and plan confidence 0.88; script auto-approves the plan gate |
| 4 | 1:10–1:50 | Trace explorer :8512 | The running/finished task's tree: wave 1 `execute:r1/r2/r3` in parallel with `web_search` tool spans; expand one LLM span to its prompt/response |
| 5 | 1:50–2:20 | Trace explorer | `review:w1` score 2 (yellow) with "Missing citations…" feedback → the second `execute:w1` wave → score 5. The rejection→rework loop in one picture |
| 6 | 2:20–3:10 | Review UI :8511 | The final-memo approval: trigger badge, execution progress, proposed deliverable with reasoning, relevant memories; ask the chat panel "What sources does the memo cite?"; click **Approve** |
| 7 | 3:10–3:35 | Terminal | Demo epilogue: the memo, waves, reviewer verdicts, memory retrieval/write-back counts, escalations with human review time, `cost: $…` |
| 8 | 3:35–4:05 | Review UI → 🧠 Memory dashboard | Episodes/facts/preferences with importance & access counts — the lessons just learned; mention consolidation/expiration and the right-to-forget button |
| 9 | 4:05–4:45 | Trace explorer | 💰 Costs tab (per-agent cost, the four aggregate rollups), then ⏪ Replay: replay the demo task deterministically, show the fork-at-step control |
| 10 | 4:45–5:00 | README | Hero diagram + closing framing line: production infrastructure for autonomous AI workflows |
