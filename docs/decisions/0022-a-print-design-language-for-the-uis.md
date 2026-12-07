# 0022. A print design language for the three UIs, drawn as routes and notes

Date: 2026-12-07. Status: accepted.

## Context

The project has three Streamlit UIs: the retrieval service's ask page (:8501), the agent
service's review queue (:8511) and its trace explorer (:8512). The Phase 5 videos are shot
in them. They used Streamlit's default theme, emoji headings, metric rows, JSON blocks and
tables. What makes the system worth watching was there only as numbers: the route a
question takes through keyword and meaning search, fusion, re-ranking and the confidence
gate; which claim each citation backs; where a person stops an agent's task; where the
money goes.

The constraints:

- **No new Python dependency.** CI runs the tests without Streamlit, and the UIs' images
  install only Streamlit and an HTTP client.
- **Streamlit sanitises HTML.** `st.html` runs DOMPurify's HTML profile, which drops SVG
  entirely. `st.markdown(..., unsafe_allow_html=True)` keeps SVG, ids, inline styles and
  CSS custom properties, and removes scripts and event handlers. Its Markdown pass still
  rewrites `:material/name:` inside raw HTML, swaps `<pre>` for its own code block, and
  ends an HTML block at a blank line.
- **Model and document text reaches the page.** Answers, passages, plans and span
  attributes come from models and documents and must be escaped before they become markup.
- **The storyboard's framing rules.** No latency, duration, wall clock or review time
  inside a designed frame, and the capture scripts' selectors either stay or are listed.
- **Light theme only**, for one look in every video.

## Decision

One design language for all three UIs: print inks on warm paper, routes drawn like a
transit map, the answer set as a page with margin notes, and the agent's work as memos and
a ledger. Streamlit's theme and the bundled serif set the base; our own HTML and SVG
blocks, built by pure functions in each service's `ui/design.py`, draw the rest. Motion is
CSS only.

**The inks.** No gradients, glows, shadows, purple, indigo, teal or emoji headings.

| Ink | Hex | Used for |
|---|---|---|
| Vermilion | `#C2502F` | answers, note markers, the gate's tick, stamps, the costliest row, the primary button |
| Ochre | `#C4912F` | keyword search (BM25), warnings |
| Sage | `#7D8C5B` | meaning search (embeddings), "verified", a cleared signal |
| Slate | `#5B7186` | the agents' lines and stations |
| Ink | `#1E1B16`, `#4A443A` | text, rules, stations |
| Muted | `#6B6457` | labels, data captions |
| Paper | `#F5F0E6`, `#ECE5D6` | the page, the sidebar and inputs |
| Rule | `#D8CEBB` | hairlines |

**Type.** Source Serif 4 (SIL Open Font License, vendored with its licence in each UI's
`static/fonts/`, served by Streamlit's static serving) for answers, notes, memos and
headings; Streamlit's Source Sans for the controls; mono with tabular figures for data.
Labels are small capitals, letterspaced.

**The theme** lives in `ui/.streamlit/config.toml` beside each app, where Streamlit looks
for it whichever folder `streamlit run` starts in, so the images need no change: their
`COPY ui ./ui` already carries it. Streamlit's own palette is mapped onto the inks.

**The ask page.** The question is a serif running head. Above the answer, the route the
question took: two branches for keywords and meaning in hybrid mode, then fuse, re-rank,
the gate (a short ink bar) and the answer, each with its data above it in mono (`BM25`,
`embeddings`, `RRF .7/.3`, `20 → 5`, `0.986 ≥ 0.895`, `2 cited`), taken from the response
and `GET /v1/config`. The answer is set at book width; each cited claim is underlined in
vermilion with a superscript, and its source is a margin note with the file, the section,
the closest excerpt in italics and "verified against the passage" when the citation check
passed (a failed check is flagged in vermilion). A strip below gives the confidence on a
scale with the gate marked, citations verified, and passages kept. A refusal runs the
route to a buffer stop at the gate, shows the best passage's score short of the gate's
tick, says "Not in these documents." and lists the closest passages faintly. Latency and
cost move into a collapsed expander at the bottom.

The scale's marker is the best passage's score, the number the gate compares
(`retrieval_confidence`); the strip's headline is the composite confidence. A refusal
shows no headline confidence.

**The review queue.** Each approval is a memo: the gate and its question as the title,
the plan's subtasks as a slate route with the gate as a signal whose lamp is vermilion,
then the request, the trigger, the agent's reasoning, the plan or the deliverable, and
the subtasks with their specialists and tools. A decision stamps the memo ("Plan
approved", "Cleared for delivery", "Plan rejected" and so on, with the date), the lamp
turns sage and the train runs on. The raw context is in an expander. The final gate's
memo lists the task's tool calls from the trace's cost summary.

**The trace explorer.** The trace is a route map: the task's top-level steps on one line
(every run of it, since a task that paused at a gate resumes in a new root span), review
gates as signals with the decision's colour, and each step's spans on a branch below,
marked as model calls, tool calls, other steps or failures. Names and statuses only; the
timed list is in a collapsed expander. "Inspect a span" is a definition list in groups:
the span, its OpenTelemetry `gen_ai.*` attributes, its other attributes, and, set apart
last, `duration_ms` and `latency_ms`. Costs is a ledger: the total on a rolling counter,
tokens and calls, then a row per agent and model with the agent in serif, the model in
mono, a bar to scale (the costliest in vermilion) and the cost, under a double-ruled
total. Wall clock and review time sit on their own line below it.

**Motion.** Lines draw themselves, stations fill in turn, a train runs the route, notes
slide in, underlines draw left to right, the stamp lands, the ledger's bars grow and the
counter rolls. It is a replay after the data arrives, never a timing, and it plays when a
block first renders; a rerun with the same block leaves it still. `prefers-reduced-motion`
turns it off.

**Escaping.** Every piece of model, document, task and user text goes through `esc` or
`inline` (code spans) before it reaches markup; colons are escaped too, so Streamlit's
icon shortcodes cannot fire. The helpers are unit-tested without Streamlit.

**The README's transit maps** (`docs/img/request-path-{light,dark}.svg`) take the same
inks: slate for the agent line, sage for retrieval, warm grey for the MCP link and
vermilion for the dashed lines where a person can step in. Shapes and text are unchanged.

## Consequences

- The UIs show the system's mechanism, not only its numbers, and the videos can be framed
  without durations.
- The capture scripts' selectors change. Kept: the RAG UI's `aria-label="Question"` input
  and Ask button, the review queue's primary button (now named "Approve", without the
  emoji), the trace explorer's `Span` combobox and its tab names (now "Trace", "Costs",
  "Replay"). New hooks: `.gw-view`, `.gw-route-svg`, `.gw-notes`, `.gw-strip`,
  `.gw-refusal`, `.gw-memo[data-gate]`, `.gw-stamp`, `.gw-tracemap`, `.gw-inspect`,
  `.gw-ledger`.
- The shared CSS rules, the palette constants, the theme and the fonts exist twice, once
  per service, because each service builds its own image from its own folder. They are
  kept in step by hand.
- The blocks depend on how Streamlit's Markdown renderer treats raw HTML. An upgrade can
  change that; the unit tests cover the helpers, not the rendering, so screenshots are the
  check after an upgrade. Tested on Streamlit 1.64 (agent UIs) and 1.68 (ask page).
- Each UI image carries about 280 KB of fonts.
- Animations replay when a hidden tab is first shown or shown again, since a browser
  restarts animations on elements that were not displayed.
- A dark theme would need its own inks; it is not planned.

## Alternatives

- **Custom Streamlit components** (React in an iframe). Full control and real scripting,
  but a JavaScript build, a new package per UI, and iframes that size and theme apart from
  the page.
- **A separate front end** (a single-page app over the APIs). The best result for the
  most work, and a fourth service to build, test and deploy.
- **Theme only.** Streamlit's theme and fonts alone recolour the defaults but cannot draw
  a route, a margin note, a memo or a ledger.
- **`st.html` for the blocks.** It sanitises SVG away.
- **Animated images or Lottie files.** Assets to keep in step with the data, and a
  player dependency.
- **Fonts from a CDN.** A third-party request from every viewer and a page that breaks
  offline.
- **Charts for the ledger and the route** (Streamlit's charts or Altair). They draw data,
  not a map, and their styling stops short of the print look.
