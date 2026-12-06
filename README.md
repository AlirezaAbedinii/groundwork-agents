# Groundwork

Grounded multi-agent research assistant: LangGraph, MCP, hybrid RAG, evals, Azure/Terraform

[![CI](https://github.com/AlirezaAbedinii/groundwork-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/AlirezaAbedinii/groundwork-agents/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Groundwork is a research assistant that answers questions from a collection of
documents and carries out multi-step tasks on top of those answers. It is built
from two services:

- **Retrieval service** (`services/rag`): indexes technical documents and
  answers questions with citations. Retrieval combines keyword and vector
  search with a reranker, and the service refuses to answer when the documents
  do not support an answer.
- **Agent service** (`services/agent`): breaks a request into tasks, runs
  specialist agents that call tools through the providers' native tool calling,
  pauses for human approval when a step calls for it, and records a trace of
  every step with its cost.

The agents reach the retrieval service over MCP: its search and question
answering are tools the research specialist can call, under the same
permissions, rate limits and tracing as its other tools. One evaluation suite
measures both services over their APIs. Terraform deploys the whole system to
Azure on demand, and a scheduled guard deletes it if it's left running.

## Results

Every number here is recomputed from committed records by `make eval-score`, for
$0 and without a service or a key ([details](eval/README.md#results-at-a-glance)).

**Agent tasks**: the same 13 tasks the agent's changes were developed against, with
the same models (`gpt-4o` plans, `gpt-4o-mini` specialists, `claude-sonnet-5`
reviews), before and after those changes. The current run ran each task twice
([report](eval/reports/agent-2026-12-03/agent.md); [first run](eval/reports/agent.md)).

| | first run (2026-10-14) | current (2026-12-03) |
|---|---|---|
| tasks passed | 1/13 | **8/13 in every run**, 9/13 in at least one |
| runs that completed | 7/13 | **24/26** |
| required tool calls made (recall) | 0.795 | **1.000** |
| calls to the task's tools (precision) | 0.652 | **1.000** |
| tool-call error rate | 0.233 | **0.000** |
| cost per task | $0.081 | **$0.024** |
| wall-clock per task | 143 s | **36 s** |

No task that passed before fails now, and 7 that failed pass in every run (exact
McNemar p 0.016); the scoring rules changed between the runs
([ADR 0008](docs/decisions/0008-agent-evaluation.md)), so part of a change can come
from the rules. What changed, each with its record:
[an approval buys one attempt and each subtask has a cap](docs/decisions/0015-bounded-subtask-attempts.md),
[tool contracts the model can act on](docs/decisions/0016-tool-contracts-the-model-can-act-on.md),
[plans from the tools, checked before they run](docs/decisions/0017-plans-from-the-tools-checked-before-they-run.md),
[required files checked before delivery](docs/decisions/0019-required-files-checked-before-delivery.md),
[review from the evidence](docs/decisions/0020-review-from-the-evidence.md), and
[a new re-ranker for hybrid search](docs/decisions/0021-hybrid-reranks-with-gte.md).

**The task judge, checked**: two model graders from other providers than the judge
(`claude-haiku-4-5`), Gemini Neon 4 and GPT 6.2 Sol, graded 18 of its verdicts on these
tasks without seeing its verdict or each other's. **Each agrees with the judge on 17 of 18, and they
agree with each other on all 18.** They are models, not a person.

**Retrieval** ([report](eval/reports/rag.md)), on a 197-question golden set over the
uv, Pydantic and FastAPI docs: hybrid search finds **79 %** of the needed facts in the
top 10 (dense 74 %), and on the test split its nDCG@10 is **+0.096** above dense,
question by question (95 % interval +0.055 to +0.140). 69–70 % of answers are
correct in either mode, and **every unanswerable question is refused**. A model from
another provider than the generator judges the answers, checked against a person's
blind grades.

## How a request flows

```mermaid
flowchart TB
    client(["Client: UI, API or eval harness"])
    human(["Approver"])
    subgraph agent["Agent service: services/agent"]
        api["FastAPI"] --> plan["Supervisor plans from<br/>the tools each specialist owns"]
        plan --> spec["Specialists: research,<br/>analysis, writing, code"]
        spec --> reg["Tool registry: permissions,<br/>per-task limits, invocation log"]
        spec --> review["Reviewer, on another provider<br/>by default, shown the tool results"]
        review --> synth["Synthesis and<br/>file check"]
    end
    subgraph mcp["MCP server: mcp/"]
        tools["search, ask, list_sources"]
    end
    subgraph retrieval["Retrieval service: services/rag"]
        rag["FastAPI"] --> hybrid["BM25 and vectors, fused (RRF),<br/>re-ranked"]
        hybrid --> gate["ask: refuse below the threshold,<br/>else answer with citations"]
    end
    local["db_query, file_read, file_write,<br/>code_exec, api_call"]
    agentdb[("Postgres: tasks, tool log, traces,<br/>checkpoints, long-term memory")]
    ragdb[("Postgres + pgvector:<br/>document chunks")]
    client -->|"POST /tasks"| api
    human -.->|"approve, modify, reject, take over"| api
    api --- agentdb
    reg --> local
    reg -->|"MCP, streamable HTTP"| tools
    tools -->|"HTTP: /v1/search, /v1/ask, /v1/documents"| rag
    hybrid --- ragdb
```

## Layout

| Path | Contents |
|---|---|
| [`services/rag`](services/rag/README.md) | Retrieval service: ingestion, hybrid search over Postgres with pgvector, reranking, API, UI |
| [`services/agent`](services/agent/README.md) | Agent service: supervisor and specialist agents, tools, approvals, tracing, API, UIs |
| [`mcp/`](mcp/README.md) | MCP server: the retrieval service's search, ask and list_sources as tools |
| [`eval/`](eval/README.md) | Evaluation across both services: retrieval, answers, refusals and agent tasks, with published reports |
| [`infra/`](infra/README.md) | Terraform and scripts for Azure: Container Apps, Postgres, Key Vault, Application Insights; the deploy and the time limit |
| [`docs/decisions/`](docs/decisions/README.md) | Architecture decision records |

## Quickstart

Each service has its own Docker Compose stack. Clone once, then start the one
you want.

```bash
git clone https://github.com/AlirezaAbedinii/groundwork-agents.git
cd groundwork-agents
```

Retrieval service (needs an OpenAI API key in `.env`):

```bash
cd services/rag
cp .env.example .env
docker compose up -d --build && docker compose run --rm seed
```

Agent service (runs without API keys when `MOCK_LLM=1` is set in `.env`):

```bash
cd services/agent
cp .env.example .env
docker compose up -d --build && make demo
```

To let the agents search the documents, start the retrieval stack (it serves
MCP on port 8001) and set `MCP_RAG_URL` in `services/agent/.env`; its
`.env.example` shows the values.

The service READMEs cover endpoints, configuration and local development.
`make test` at the repository root runs all four test suites: both services,
the MCP server and the evaluation suite.

## Run it on Azure

The three services run as Azure Container Apps that scale to zero, with Postgres
(pgvector), Key Vault and Application Insights. After a one-time `make bootstrap`,
`make up` creates the stack in about 10 minutes, seeded with the evaluated collection,
and `make down` deletes it; image updates deploy from GitHub Actions over OIDC. Down,
it costs about $0.01 a month; up, Azure's free amounts cover about 28 hours a month,
and a two-hour session with real models cost $0.06 in API calls. See
[`infra/`](infra/README.md).

## Limits

- **One operator.** There is no authentication: `user_id` only scopes memory, and
  anyone who can reach an API or UI can use it. On Azure, IP allow-lists are the only
  access control ([ADR 0010](docs/decisions/0010-azure-topology-and-access.md)).
- **Not hardened.** No guardrails on inputs or outputs and no security review.
  Model-written code runs in a Docker sandbox with no network locally, and code
  execution is off in the cloud ([ADR 0009](docs/decisions/0009-inline-runs-in-the-cloud.md)).
- **`db_query` can read more than the demo data.** It runs one `SELECT` in a read-only
  transaction with the seeded `demo` schema first on the search path, but as the
  agent's own database user, so a qualified name such as `public.llm_calls` reads the
  agent's own tables, prompts and memories included
  ([ADR 0016](docs/decisions/0016-tool-contracts-the-model-can-act-on.md)).
- **Small samples.** 13 agent tasks and 197 questions: the reports give 95 % intervals,
  and they are wide.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Two services with tests and CI, brought into one repository | done |
| 1 | Native tool calling and structured outputs in the agent loop | done |
| 2 | Retrieval service exposed as an MCP server; the agents consume it as a client | done |
| 3 | Real corpus in pgvector; retrieval, answer and agent evaluation with published metrics | done |
| 4 | Azure deployment with Terraform: Container Apps, Postgres, Key Vault, Application Insights | done |
| 4b | Agent reliability and retrieval tuning: bounded retries, tool contracts, capability-aware planning, evidence-aware review; a larger golden set and a hybrid-search ablation ([ADR 0014](docs/decisions/0014-an-agent-reliability-phase-before-presentation.md)) | done |
| 5 | Results, screenshots and a recorded demo | in progress |

## License

MIT. See [LICENSE](LICENSE).
