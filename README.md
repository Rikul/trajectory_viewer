# Trajectory Viewer

<a href="screenshot1.png"><img src="screenshot1.png" alt="Trajectory Viewer screenshot" width="600"></a>

A minimal viewer for agent trajectories. Supported formats (detected automatically):

| Format | Detected by | Notes |
|---|---|---|
| **ATIF** (Harbor / terminus-2 `trajectory.json`) | `steps[]` | parse errors / warnings from terminus feedback; "task complete" from `mark_task_complete` |
| **SWE-agent** `.traj` | `trajectory[]` or `attempts[]` | thought / action / observation per step; model and instance from `replay_config`; retry-loop files show the chosen (or last) attempt |
| **mini-swe-agent** (v1 text mode, v2 tool calls) | `messages[]` + `trajectory_format: "mini-swe-agent-*"` | format errors and command exceptions/timeouts flagged; exit status on the last step |
| **Anthropic Messages** | `messages[]` with `tool_use` / `tool_result` / `thinking` blocks | top-level `system`; per-message `usage` |
| **Chat logs** (OpenAI format) | `messages[]` (+ optional `llm_calls[]`), or a bare JSON array / JSONL of messages | each assistant message is a step, paired in order with `llm_calls` for tokens / cost; tool results become its observation |
| **Claude Code sessions** (`~/.claude/projects/<project>/<session>.jsonl`) | JSONL records with `type: "user" \| "assistant"` + `message` | streamed replies merged into one step; follows the `parentUuid` thread (so rewound branches drop out, compactions are crossed, parallel tool results kept); subagent / sidechain lines hidden; interrupts, API errors and tool errors flagged; title from `ai-title` / `summary` |
| **Claude Code stream-json** (`claude -p --output-format stream-json`, Agent SDK) | same records + `system`/`init` and `result` lines | cost, turns, duration and outcome from the `result` line |
| **Codex CLI rollouts** (`~/.codex/sessions/**/rollout-*.jsonl`) and OpenAI Responses API items | JSONL `session_meta` / `response_item` / `event_msg` wrappers, or unwrapped `message` / `function_call` / `reasoning` items | per-call and total tokens from `token_count` events; outputs paired by `call_id`; non-zero exit codes flagged |
| **Gemini CLI chats** (`~/.gemini/tmp/<project>/chats/session-*.json`) | `messages[]` with `type: "gemini"` | thoughts as reasoning, tool calls with their results; info / warning / error messages shown as notices |

- Upload `.json` / `.jsonl` / `.ndjson` / `.traj` files from the collapsible sidebar (click or drag-and-drop). They're stored on the server in `trajectories/`;
  uncheck **Save trajectory** to keep an upload only in a temp directory that is deleted when the server stops
  (marked *temp* in the list).
- Click a trajectory to view it: header with model / harness / token totals, plus one collapsible row per step.
- Filter by **All / Warnings + errors / Errors only / Warnings only**, search across messages, commands and outputs, and **Expand all / Collapse all**.
- **▶ Replay** plays the trajectory back as an animated conversation: prompts appear, the agent's reasoning and
  messages type out, tool calls and their output follow, step by step. Pause / resume, jump between steps,
  scrub the timeline (error / warning / completion steps are marked on it) and change speed (0.5×–8×, remembered).
  Each expanded step also has **Replay from here**. When steps have timestamps, the pause between steps follows
  the real gap (20× faster, capped at 2.5 s) and the header shows the run time.

  | Key | Action |
  |---|---|
  | Space / K | play / pause |
  | ← / → | previous / next step |
  | Home / End | start / end |
  | + / − | faster / slower |
  | Esc | close |

  With *reduce motion* enabled in the OS, text appears whole instead of being typed out.

## Run

```bash
npm install
npm run build   # compiles src/server.ts -> dist/, src/client/app.ts -> public/app.js
npm start       # http://localhost:3000
```

Environment variables: `PORT` (default `3000`), `TRAJECTORY_VIEWER_HOST` (default `127.0.0.1`; the API has no
auth, so only expose it on other interfaces deliberately, e.g. `0.0.0.0`), `TRAJECTORIES_DIR` (default
`./trajectories`). Uploads are capped at 100 MB.

## Tests

```bash
npm test   # build + typecheck + node:test; needs Node >= 22.18, which runs the .ts tests directly (checked up front)
```

- `tests/formats.test.ts` — one fixture per supported format in `tests/fixtures/`, checking step mapping, tool
  calls / observations, metrics and error / warning / completion flags.
- `tests/replay-timeline.test.ts` — replay timing: segment order, durations, real-time gaps, seeking helpers, and a
  timeline for every fixture.
- `tests/fuzz.test.ts` — seeded fuzz (20k random objects and 20k random record lists) plus known-awkward shapes:
  `normalize()` must never throw.
- `tests/server.test.ts` — starts the server on a random port with a temp directory: upload / list / read / delete,
  duplicate and concurrent same-name uploads, 413 for oversized bodies, path traversal, loopback binding, and a
  clear exit message when it can't listen.

CI (`.github/workflows/ci.yml`) runs `npm test` on Node 22.18 (the minimum) and 24 for every pull request and
push to `main`.

## Layout

- `src/server.ts` — Node `http` server (no framework): static files + JSON API
  - `GET /api/trajectories` — list
  - `POST /api/trajectories?name=<file>.json` — upload (raw JSON or JSON Lines body; name collisions get a `-N` suffix)
  - `GET|DELETE /api/trajectories/<file>.json`
- `src/client/app.ts` — client-side TypeScript, compiled to plain browser JS
- `src/client/replay-timeline.ts` — turns a trajectory into a timed script (pure, unit-tested);
  `src/client/replay.ts` — the replay window (`<dialog>` + `requestAnimationFrame` player)
- `src/client/parse.ts` — reads a file's text as JSON or JSON Lines (damaged lines, such as a cut-off record or the NUL bytes
  a crash can leave, are skipped and listed in the header); shared by the client and the server's upload check
- `src/client/formats.ts` — converts supported formats into the viewer's ATIF-shaped model (`src/client/types.ts`)
- `public/` — `index.html`, `styles.css`

Step markers: red = error (parse / format / tool error), amber = warning (incl. non-submitted exit statuses
such as `LimitsExceeded`), green = task complete / submitted / final answer.
