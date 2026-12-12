import type { Step, ToolCall, Trajectory } from "./types.ts";

// Converters from other trajectory formats into the viewer's (ATIF-shaped) model.
// Supported: ATIF, chat logs (OpenAI messages + llm_calls), Anthropic Messages content blocks,
// mini-swe-agent (v1 text mode and v2 tool calls), SWE-agent .traj files, Gemini CLI chat files, and the
// JSON Lines logs of Claude Code (sessions and stream-json output) and Codex CLI (rollouts / Responses API items).
// JSON Lines arrive here as an array of records (see parse.ts).

type Obj = Record<string, any>;
const isObj = (v: unknown): v is Obj => !!v && typeof v === "object" && !Array.isArray(v);
const num = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) ? v : undefined);

/** Turn any supported trajectory JSON into the viewer's model, or return null. */
export function normalize(raw: unknown): Trajectory | null {
  if (Array.isArray(raw)) return fromRecords(raw);
  if (!isObj(raw)) return null;
  if (Array.isArray(raw.steps)) return raw as Trajectory; // ATIF
  if (Array.isArray(raw.trajectory) || Array.isArray(raw.attempts)) return fromSweAgent(raw);
  if (Array.isArray(raw.messages)) {
    if (String(raw.trajectory_format ?? "").startsWith("mini-swe-agent") || raw.info?.mini_version)
      return fromMiniSweAgent(raw);
    if (raw.projectHash != null || raw.messages.some((m: unknown) => isObj(m) && m.type === "gemini")) return fromGeminiCli(raw);
    return fromChatLog(raw);
  }
  return null;
}

/** A JSON array or JSON Lines file: pick the format from what its records look like. */
function fromRecords(records: unknown[]): Trajectory | null {
  const objs = records.filter(isObj);
  if (!objs.length) return null;
  if (objs.some(isCodexRecord)) return fromCodex(objs);
  if (objs.some((r) => (r.type === "user" || r.type === "assistant") && isObj(r.message))) return fromClaudeCode(objs);
  if (records.length === 1) {
    const whole = normalize(objs[0]); // a one-line JSONL holding a whole trajectory
    if (whole) return whole;
  }
  if (objs.some((r) => typeof r.role === "string")) return fromChatLog({ messages: objs }); // bare message list
  return null;
}

const TOOL_ERROR_RE = /^\s*(error executing|error:|traceback \(most recent call last\))/i;
const MINI_V1_FORMAT_ERROR_RE = /please always provide exactly one action|format error:/i;

function parseArgs(v: unknown): unknown {
  if (typeof v !== "string") return v;
  try {
    return JSON.parse(v);
  } catch {
    return v;
  }
}

function textOf(v: unknown): string {
  if (typeof v === "string") return v;
  if (Array.isArray(v)) return v.map(textOf).filter(Boolean).join("\n");
  if (isObj(v)) return typeof v.text === "string" ? v.text : "";
  return "";
}

function addResult(step: Step, content: unknown, callId?: string): void {
  (step.observation ??= { results: [] }).results!.push({ source_call_id: callId, content });
}

function flag(step: Step, key: "error" | "warning" | "complete", label: string): void {
  step.flags = { ...step.flags, [key]: label };
}

/** Badge for how a run ended: green when the agent submitted, amber otherwise (limits, errors, …). */
function flagExit(step: Step, status: string): void {
  if (/^submitted/i.test(status) || /^(completed|success)$/i.test(status)) flag(step, "complete", status);
  else flag(step, "warning", `exit: ${status}`);
}

/** Per-run sums; a field is undefined when no step reported it (so "not reported" never shows as 0). */
interface Totals {
  prompt?: number;
  completion?: number;
  cached?: number;
  cost?: number;
}

/** Usage numbers from an OpenAI/litellm usage object or an Anthropic one. */
function readUsage(u: Obj | undefined): Step["metrics"] {
  if (!isObj(u)) return undefined;
  const prompt = num(u.prompt_tokens) ?? num(u.input_tokens);
  const cached =
    num(u.prompt_tokens_details?.cached_tokens) ?? num(u.cache_read_input_tokens) ?? num(u.input_tokens_details?.cached_tokens);
  // Anthropic's input_tokens excludes cache reads/writes; add them so "prompt" means the full prompt.
  const fullPrompt =
    u.input_tokens != null && u.prompt_tokens == null
      ? (prompt ?? 0) + (num(u.cache_read_input_tokens) ?? 0) + (num(u.cache_creation_input_tokens) ?? 0)
      : prompt;
  return {
    prompt_tokens: fullPrompt,
    completion_tokens: num(u.completion_tokens) ?? num(u.output_tokens),
    cached_tokens: cached,
    cost_usd: num(u.cost),
  };
}

/**
 * Epoch timestamp → ISO string. The unit (s, ms, µs or ns) is inferred from the magnitude, since present-day
 * values differ by 1000× per unit. Returns undefined for anything Date can't represent.
 */
export function epochToIso(ts: number | undefined): string | undefined {
  if (ts == null || !Number.isFinite(ts)) return undefined;
  const abs = Math.abs(ts);
  const ms = abs < 1e11 ? ts * 1e3 : abs < 1e14 ? ts : abs < 1e17 ? ts / 1e3 : ts / 1e6;
  const d = new Date(ms);
  return Number.isFinite(d.getTime()) ? d.toISOString() : undefined;
}

/** Number the steps. Also give each one `flags`, even empty: that tells the viewer this converter decided the
 * badges, so its ATIF-only text heuristics (e.g. terminus "parsing errors" feedback) don't fire on tool output. */
function finishSteps(steps: Step[]): Step[] {
  steps.forEach((s, i) => {
    s.step_id = i + 1;
    s.flags ??= {};
  });
  return steps;
}

function sumSteps(steps: Step[]): Totals {
  const sum = (key: keyof NonNullable<Step["metrics"]>): number | undefined => {
    const vals = steps.map((s) => s.metrics?.[key]).filter((v): v is number => typeof v === "number");
    return vals.length ? vals.reduce((a, b) => a + b, 0) : undefined;
  };
  return { prompt: sum("prompt_tokens"), completion: sum("completion_tokens"), cached: sum("cached_tokens"), cost: sum("cost_usd") };
}

// ---- Generic message walker (OpenAI chat, Anthropic content blocks, mini-swe-agent) ----

interface WalkOptions {
  /** Per-assistant-message call info, paired in order (chat-log `llm_calls`). */
  calls?: Obj[];
  /** mini-swe-agent: user messages after an action are observations / format errors. */
  mini?: boolean;
  /** Also timestamp non-agent steps from `extra.timestamp` (agent steps always are). */
  stampAll?: boolean;
}

function walkMessages(messages: unknown[], opts: WalkOptions = {}): { steps: Step[]; exitStatus?: string } {
  const steps: Step[] = [];
  let lastAgent: Step | undefined;
  let callIdx = 0;
  let exitStatus: string | undefined;

  for (const m of messages) {
    if (!isObj(m)) continue;
    const extra: Obj = isObj(m.extra) ? m.extra : {};
    const blocks: Obj[] = Array.isArray(m.content) ? m.content.filter(isObj) : [];

    if (m.role === "assistant") {
      const call: Obj = opts.calls?.[callIdx++] ?? {};
      const toolCalls: ToolCall[] = (Array.isArray(m.tool_calls) ? m.tool_calls.filter(isObj) : []).map((tc: Obj) => ({
        tool_call_id: tc.id,
        function_name: tc.function?.name ?? tc.name,
        arguments: parseArgs(tc.function?.arguments ?? tc.arguments),
      }));
      let message: unknown = m.content;
      let reasoning: unknown = m.reasoning_content ?? m.reasoning ?? m.thinking;
      if (blocks.length) {
        // Anthropic-style content blocks
        message = blocks.filter((b) => b.type === "text").map((b) => b.text).join("\n\n");
        const thinking = blocks.filter((b) => b.type === "thinking" || b.type === "redacted_thinking");
        if (thinking.length) reasoning = thinking.map((b) => b.thinking ?? "[redacted thinking]").join("\n\n");
        for (const b of blocks.filter((b) => b.type === "tool_use"))
          toolCalls.push({ tool_call_id: b.id, function_name: b.name, arguments: b.input });
      }
      if (opts.mini && !toolCalls.length) {
        // mini-swe-agent text mode: v2 stores parsed actions, v1 only has the ```bash block in the text.
        const actions: Obj[] = Array.isArray(extra.actions) ? extra.actions.filter(isObj) : [];
        const cmds = actions.length
          ? actions.map((a) => String(a.command ?? ""))
          : [...textOf(m.content).matchAll(/```(?:bash|sh)?\s*\n([\s\S]*?)\n```/g)].map((x) => x[1]);
        for (const command of cmds) toolCalls.push({ function_name: "bash", arguments: { command } });
      }

      const response: Obj = isObj(extra.response) ? extra.response : {};
      const metrics = readUsage(call.usage ?? m.usage ?? response.usage) ?? {};
      if (metrics.cost_usd == null) metrics.cost_usd = num(extra.cost);
      const details = [
        num(call.duration_s) != null && `llm ${call.duration_s.toFixed(2)}s`,
        (call.finish_reason ?? m.stop_reason ?? response.choices?.[0]?.finish_reason) &&
          `finish ${call.finish_reason ?? m.stop_reason ?? response.choices[0].finish_reason}`,
        num(call.usage?.completion_tokens_details?.reasoning_tokens) != null &&
          `reasoning ${call.usage.completion_tokens_details.reasoning_tokens.toLocaleString("en-US")}`,
      ].filter(Boolean) as string[];

      lastAgent = {
        source: "agent",
        model_name: call.model ?? m.model ?? response.model,
        timestamp: epochToIso(num(extra.timestamp)),
        message,
        reasoning_content: reasoning,
        tool_calls: toolCalls,
        metrics,
        details,
      };
      if (isObj(m.__flags)) lastAgent.flags = { ...m.__flags };
      steps.push(lastAgent);
      continue;
    }

    if (m.role === "tool" && lastAgent) {
      addResult(lastAgent, m.content, m.tool_call_id);
      if (extra.exception_info || TOOL_ERROR_RE.test(textOf(m.content))) flag(lastAgent, "error", "tool error");
      continue;
    }

    if (m.role === "exit") {
      exitStatus = String(extra.exit_status ?? m.content ?? "exit");
      if (!lastAgent) steps.push({ source: "system", message: m.content });
      continue;
    }

    if (m.role === "user" && lastAgent) {
      // Anthropic tool results arrive as user messages made of tool_result blocks.
      const results = blocks.filter((b) => b.type === "tool_result");
      for (const r of results) {
        addResult(lastAgent, r.content, r.tool_use_id);
        if (r.is_error || TOOL_ERROR_RE.test(textOf(r.content))) flag(lastAgent, "error", "tool error");
      }
      if (results.length) {
        const rest = blocks.filter((b) => b.type !== "tool_result");
        if (rest.length)
          steps.push({ source: "user", message: rest, ...(opts.stampAll ? { timestamp: epochToIso(num(extra.timestamp)) } : {}) });
        continue;
      }
      if (opts.mini) {
        const text = textOf(m.content);
        if (extra.interrupt_type === "FormatError" || MINI_V1_FORMAT_ERROR_RE.test(text)) {
          addResult(lastAgent, m.content);
          flag(lastAgent, "error", "format error");
          continue;
        }
        if ("returncode" in extra || "raw_output" in extra || /^\s*<(returncode|exception)>/.test(text)) {
          addResult(lastAgent, m.content);
          if (extra.exception_info || /^\s*<exception>/.test(text)) flag(lastAgent, "error", "tool error");
          continue;
        }
      }
    }

    const step: Step = { source: m.role === "user" ? "user" : String(m.role ?? "message"), message: m.content };
    if (opts.stampAll) step.timestamp = epochToIso(num(extra.timestamp));
    if (isObj(m.__flags)) step.flags = { ...m.__flags };
    steps.push(step);
  }
  return { steps, exitStatus };
}

/** Mark how the run ended: an explicit exit status, else the last text-only assistant reply. */
function markEnding(steps: Step[], exitStatus?: string): void {
  const agents = steps.filter((s) => s.source === "agent");
  const last = agents[agents.length - 1];
  if (!last) return;
  if (exitStatus) flagExit(last, exitStatus);
  else if (!last.tool_calls?.length) flag(last, "complete", "final answer");
}

function systemStep(system: unknown): Step[] {
  const text = textOf(system);
  return text ? [{ source: "system", message: text }] : [];
}

// ---- Chat logs and Anthropic Messages ----

/**
 * { messages: [...], llm_calls?: [{model, duration_s, finish_reason, usage}], system_prompt? | system?,
 *   usage_total?, model?, ... }. Messages may use OpenAI tool_calls or Anthropic content blocks.
 */
function fromChatLog(raw: Obj): Trajectory {
  // Calls are paired with assistant messages in order, so skip calls marked as having produced no
  // message (a provider returning zero choices). Don't infer that from null usage / finish_reason:
  // real calls can have both null.
  const calls: Obj[] = (Array.isArray(raw.llm_calls) ? raw.llm_calls : []).filter(
    (c: unknown) => isObj(c) && !c.no_choices,
  );
  const { steps: walked } = walkMessages(raw.messages, { calls });
  const steps = finishSteps([...systemStep(raw.system_prompt ?? raw.system), ...walked]);
  markEnding(steps);

  const anthropic = (raw.messages as unknown[]).some(
    (m) => isObj(m) && Array.isArray(m.content) && m.content.some((b: Obj) => isObj(b) && /^(tool_use|tool_result|thinking)$/.test(b.type)),
  );
  const t = sumSteps(steps);
  const total: Obj = raw.usage_total ?? {};
  const meta: [string, string][] = [];
  if (raw.channel) meta.push(["Channel", String(raw.channel)]);
  if (num(raw.duration_s) != null) meta.push(["Duration", `${raw.duration_s.toFixed(1)}s`]);
  if (raw.started_at) meta.push(["Started", String(raw.started_at).replace("T", " ").slice(0, 19)]);
  if (num(raw.history_message_count) != null)
    meta.push(["Prior history", `${raw.history_message_count} msgs (not included)`]);

  const ids = [raw.conversation_id != null && `conversation ${raw.conversation_id}`, raw.message_id != null && `message ${raw.message_id}`];
  return {
    schema_version: anthropic ? "anthropic-messages" : raw.version != null ? `chat-log v${raw.version}` : "chat-log",
    session_id: raw.conversation_id != null ? String(raw.conversation_id) : raw.id != null ? String(raw.id) : undefined,
    task_name: ids.filter(Boolean).join(" · ") || undefined,
    agent: { model_name: raw.model ?? calls.find((c) => c.model)?.model ?? steps.find((s) => s.model_name)?.model_name },
    steps,
    final_metrics: {
      total_prompt_tokens: num(total.prompt_tokens) ?? t.prompt,
      total_completion_tokens: num(total.completion_tokens) ?? t.completion,
      total_cached_tokens: t.cached,
      total_cost_usd: t.cost,
      total_steps: steps.length,
    },
    meta,
  };
}

// ---- mini-swe-agent ----

/** { info: {model_stats, config, mini_version, exit_status, submission}, messages: [...], trajectory_format, instance_id? } */
function fromMiniSweAgent(raw: Obj): Trajectory {
  const info: Obj = raw.info ?? {};
  const { steps: walked, exitStatus } = walkMessages(raw.messages, { mini: true });
  const steps = finishSteps(walked);
  markEnding(steps, exitStatus ?? (info.exit_status || undefined));
  if (info.submission) {
    const last = steps.filter((s) => s.source === "agent").pop();
    last?.details?.push(`submission: ${String(info.submission).length.toLocaleString("en-US")} chars`);
  }

  const t = sumSteps(steps);
  const stats: Obj = info.model_stats ?? {};
  const meta: [string, string][] = [];
  if (info.exit_status) meta.push(["Exit", String(info.exit_status)]);
  if (num(stats.api_calls) != null) meta.push(["API calls", String(stats.api_calls)]);
  return {
    schema_version: String(raw.trajectory_format ?? "mini-swe-agent"),
    task_name: raw.instance_id ?? info.instance_id,
    agent: {
      name: "mini-swe-agent",
      version: info.mini_version,
      model_name: info.config?.model?.model_name ?? steps.find((s) => s.model_name)?.model_name,
    },
    steps,
    final_metrics: {
      total_prompt_tokens: t.prompt,
      total_completion_tokens: t.completion,
      total_cached_tokens: t.cached,
      total_cost_usd: num(stats.instance_cost) ?? t.cost,
      total_steps: steps.length,
    },
    meta,
  };
}

// ---- SWE-agent (.traj) ----

/**
 * { trajectory: [{thought, action, observation, response, execution_time, state, extra_info}],
 *   history: [{role, content, message_type, is_demo?}], info: {model_stats, exit_status, submission, ...},
 *   replay_config: "<json string>", environment }. Retry-loop runs add `attempts: [<same shape>]`.
 */
function fromSweAgent(raw: Obj): Trajectory {
  // A chosen attempt is merged into the top level; otherwise use info.best_attempt_idx, else the last attempt.
  const attempts: unknown[] = Array.isArray(raw.attempts) ? raw.attempts : [];
  const bestIdx = num(raw.info?.best_attempt_idx);
  const best = bestIdx != null && Number.isInteger(bestIdx) && isObj(attempts[bestIdx]) ? attempts[bestIdx] : undefined;
  const last = attempts[attempts.length - 1];
  const run: Obj = Array.isArray(raw.trajectory) ? raw : isObj(best) ? best : isObj(last) ? last : {};
  const shownBest = (run === raw || run === best) && bestIdx != null;
  const info: Obj = { ...(isObj(run.info) ? run.info : {}), ...(isObj(raw.info) ? raw.info : {}) };
  const history: Obj[] = (Array.isArray(run.history) ? run.history : []).filter((h: unknown) => isObj(h) && !h.is_demo);
  let replay: Obj = {};
  try {
    const parsed = typeof run.replay_config === "string" ? JSON.parse(run.replay_config) : run.replay_config;
    if (isObj(parsed)) replay = parsed;
  } catch {
    /* not JSON */
  }
  const model = replay.agent?.model?.name ?? replay.agent?.model?.model_name;

  const steps: Step[] = [];
  const sys = history.find((h) => h.role === "system");
  if (sys) steps.push({ source: "system", message: sys.content });
  const task = history.find((h) => h.role === "user");
  if (task) steps.push({ source: "user", message: task.content });

  for (const item of Array.isArray(run.trajectory) ? run.trajectory : []) {
    if (!isObj(item)) continue;
    const thought = textOf(item.thought) || textOf(item.response);
    const step: Step = {
      source: "agent",
      model_name: model,
      message: thought,
      tool_calls: item.action ? [{ function_name: "action", arguments: { command: String(item.action).trimEnd() } }] : [],
      details: num(item.execution_time) != null ? [`exec ${item.execution_time.toFixed(2)}s`] : [],
    };
    if (item.observation != null && item.observation !== "") addResult(step, item.observation);
    const obs = textOf(item.observation);
    if (TOOL_ERROR_RE.test(obs) || /was cancelled because it took more than/i.test(obs)) flag(step, "error", "tool error");
    if (isObj(item.state) && Object.keys(item.state).length) step.extra = { state: item.state };
    steps.push(step);
  }
  finishSteps(steps);
  markEnding(steps, info.exit_status || undefined);

  const stats: Obj = info.model_stats ?? {};
  const meta: [string, string][] = [];
  if (info.exit_status) meta.push(["Exit", String(info.exit_status)]);
  if (num(stats.api_calls) != null) meta.push(["API calls", String(stats.api_calls)]);
  if (Array.isArray(raw.attempts) && raw.attempts.length > 1)
    meta.push([
      "Attempts",
      `${raw.attempts.length} (showing ${shownBest ? `best, #${bestIdx + 1}` : "last"})`,
    ]);
  if (run.environment) meta.push(["Environment", String(run.environment)]);

  return {
    schema_version: "swe-agent traj",
    task_name: replay.problem_statement?.id ?? replay.env?.name,
    agent: { name: "swe-agent", version: info.swe_agent_version, model_name: model },
    steps,
    final_metrics: {
      total_prompt_tokens: num(stats.tokens_sent),
      total_completion_tokens: num(stats.tokens_received),
      total_cost_usd: num(stats.instance_cost),
      total_steps: steps.length,
    },
    meta,
  };
}

// ---- Claude Code (~/.claude/projects/<project>/<session>.jsonl, and `claude -p --output-format stream-json`) ----

/**
 * One record per line: {type: "user" | "assistant" | "system" | "attachment" | "summary" | "ai-title" | ...,
 * uuid, parentUuid, isSidechain, timestamp, sessionId, cwd, gitBranch, version, message: <Anthropic message>}.
 * A streamed assistant reply is split over several lines sharing message.id (one content block each), and the
 * conversation is a tree: rewinding forks it, so the shown thread is the parentUuid chain ending at the last
 * message. stream-json output has the same user / assistant lines (no parentUuid; subagent lines carry
 * parent_tool_use_id) plus a system "init" line and a final "result" line with cost and outcome.
 */
function fromClaudeCode(records: Obj[]): Trajectory {
  const isSide = (r: Obj) => r.isSidechain === true || r.parent_tool_use_id != null;
  const msgs = records.filter(
    (r) => ((r.type === "user" || r.type === "assistant") && isObj(r.message)) || (r.type === "system" && r.subtype !== "init"),
  );
  const main = msgs.filter((r) => !isSide(r));
  const pool = main.length ? main : msgs; // a subagent's own transcript is all sidechain

  // Walk back from the last message (across compactions via logicalParentUuid). If a parent is missing from
  // the file, fall back to file order rather than show a truncated thread.
  let thread = pool;
  if (pool.length && records.some((r) => "parentUuid" in r)) {
    const byUuid = new Map<string, Obj>();
    for (const r of records) if (typeof r.uuid === "string") byUuid.set(r.uuid, r);
    const chain = new Set<Obj>();
    let cur: Obj | undefined = pool[pool.length - 1];
    let dangling = false;
    while (cur && !chain.has(cur)) {
      chain.add(cur);
      const parent: unknown = cur.parentUuid ?? cur.logicalParentUuid;
      if (typeof parent !== "string") break;
      cur = byUuid.get(parent);
      dangling = !cur;
    }
    if (!dangling) {
      // Parallel tool calls branch too: each result's parent is its own tool_use line, so keep tool-result
      // messages hanging off the thread, and every line of a reply that is on it.
      const ids = new Set([...chain].map((r) => r.message?.id).filter((id) => typeof id === "string"));
      const onThread = (r: Obj): boolean => {
        if (chain.has(r)) return true;
        if (r.type === "assistant") return ids.has(r.message.id);
        const parent = byUuid.get(r.parentUuid);
        const content: unknown = r.message?.content;
        const results = Array.isArray(content) && content.length > 0 && content.every((b) => isObj(b) && b.type === "tool_result");
        return r.type === "user" && results && !!parent && (chain.has(parent) || ids.has(parent.message?.id));
      };
      thread = pool.filter(onThread);
    }
  }

  // Rebuild Anthropic-style messages for the shared walker, merging streamed assistant lines.
  const messages: Obj[] = [];
  const byMsgId = new Map<string, Obj>();
  for (const r of thread) {
    const ms = typeof r.timestamp === "string" ? Date.parse(r.timestamp) : NaN;
    const extra = Number.isFinite(ms) ? { timestamp: ms } : {};
    if (r.type === "system") {
      const text = textOf(r.content);
      if (text) messages.push({ role: "notice", content: text, extra, __flags: r.level === "error" ? { error: String(r.subtype ?? "error") } : undefined });
      continue;
    }
    const m: Obj = r.message;
    if (r.type === "assistant") {
      const raw: unknown[] = Array.isArray(m.content) ? m.content : typeof m.content === "string" ? [{ type: "text", text: m.content }] : [];
      // Skip empty thinking blocks (only a signature is kept when thinking isn't shown).
      const blocks = raw.filter((b): b is Obj => isObj(b) && !(b.type === "thinking" && !b.thinking));
      const prev = typeof m.id === "string" ? byMsgId.get(m.id) : undefined;
      if (prev) {
        prev.content.push(...blocks);
        if (isObj(m.usage)) prev.usage = m.usage; // later lines carry the final usage
        if (m.stop_reason) prev.stop_reason = m.stop_reason;
        continue;
      }
      const msg: Obj = { role: "assistant", content: blocks, model: m.model, usage: m.usage, stop_reason: m.stop_reason, extra };
      if (r.isApiErrorMessage || m.model === "<synthetic>") msg.__flags = { error: "API error" };
      if (typeof m.id === "string") byMsgId.set(m.id, msg);
      messages.push(msg);
      continue;
    }
    messages.push({ role: r.isCompactSummary ? "summary" : r.isMeta ? "meta" : "user", content: m.content, extra });
  }

  const result = [...records].reverse().find((r) => r.type === "result");
  const init: Obj = records.find((r) => r.type === "system" && r.subtype === "init") ?? {};
  const { steps: walked } = walkMessages(messages, { stampAll: true });
  const steps = finishSteps(walked);
  for (const s of steps)
    if (s.source === "user" && /^\s*\[Request interrupted by user/.test(textOf(s.message))) flag(s, "warning", "interrupted");
  const status = result ? String(result.subtype ?? "result") : undefined;
  if (result?.is_error) {
    // An explicit failure is an error, not just an unfinished run (flagExit would show it as a warning).
    const last = steps.filter((s) => s.source === "agent").pop();
    if (last) flag(last, "error", `exit: ${status === "success" ? "error" : status}`);
  } else markEnding(steps, status);

  const lastOf = (type: string, key: string): string | undefined => {
    const r = [...records].reverse().find((x) => x.type === type && typeof x[key] === "string" && x[key]);
    return r?.[key];
  };
  const first: Obj = records.find((r) => r.cwd || r.version) ?? {};
  const model = steps.find((s) => s.source === "agent" && s.model_name && s.model_name !== "<synthetic>")?.model_name ?? init.model;
  const meta: [string, string][] = [];
  if (first.cwd ?? init.cwd) meta.push(["CWD", String(first.cwd ?? init.cwd)]);
  if (first.gitBranch) meta.push(["Branch", String(first.gitBranch)]);
  if (result) {
    meta.push(["Result", String(result.subtype ?? "")]);
    if (num(result.num_turns) != null) meta.push(["Turns", String(result.num_turns)]);
    if (num(result.duration_ms) != null) meta.push(["Duration", `${(result.duration_ms / 1000).toFixed(1)}s`]);
  }
  const rewound = pool.length - thread.length;
  const side = msgs.length - pool.length;
  const hidden = [rewound && `${rewound} from rewound branches`, side && `${side} from subagents`].filter(Boolean);
  if (hidden.length) meta.push(["Not shown", `${hidden.join(", ")} (lines)`]);

  const t = sumSteps(steps);
  const sessionId = first.sessionId ?? init.session_id ?? result?.session_id;
  return {
    schema_version: records.some((r) => "parentUuid" in r) ? "claude-code session" : "claude-code stream-json",
    session_id: sessionId != null ? String(sessionId) : undefined,
    task_name: lastOf("custom-title", "customTitle") ?? lastOf("ai-title", "aiTitle") ?? lastOf("summary", "summary"),
    agent: { name: "claude-code", version: first.version ?? init.claude_code_version, model_name: model },
    steps,
    final_metrics: {
      total_prompt_tokens: t.prompt,
      total_completion_tokens: t.completion,
      total_cached_tokens: t.cached,
      total_cost_usd: num(result?.total_cost_usd) ?? t.cost,
      total_steps: steps.length,
    },
    meta,
  };
}

// ---- Codex CLI (~/.codex/sessions/**/rollout-*.jsonl) and OpenAI Responses API items ----

const CODEX_WRAPPERS = new Set(["session_meta", "response_item", "event_msg", "turn_context", "compacted"]);
const RESPONSE_ITEMS = new Set([
  "reasoning", "function_call", "function_call_output", "custom_tool_call", "custom_tool_call_output", "local_shell_call",
  "web_search_call",
]);

function isCodexRecord(r: Obj): boolean {
  if (CODEX_WRAPPERS.has(r.type) && isObj(r.payload)) return true;
  if (RESPONSE_ITEMS.has(r.type)) return true;
  return r.type === "message" && Array.isArray(r.content) && r.content.some((c: unknown) => isObj(c) && /^(input|output)_text$/.test(c.type));
}

/** A tool output: legacy JSON string {output, metadata: {exit_code}}, text with an "Exit code: N" header line
 * (possibly after other headers such as "Wall time"), or {content, success}. */
function codexOutput(out: unknown): { content: unknown; failed: boolean } {
  let v = out;
  if (typeof v === "string" && v.trimStart().startsWith("{")) {
    const parsed = parseArgs(v);
    if (isObj(parsed) && "output" in parsed) v = parsed;
  }
  if (isObj(v)) {
    const content = v.output ?? v.content ?? v;
    const code = num(v.metadata?.exit_code);
    return { content, failed: v.success === false || (code != null && code !== 0) || TOOL_ERROR_RE.test(textOf(content)) };
  }
  const text = textOf(v);
  const code = /^Exit code: (-?\d+)\s*$/m.exec(text);
  return { content: v, failed: (code != null && code[1] !== "0") || TOOL_ERROR_RE.test(text) };
}

function codexUsage(u: unknown): Step["metrics"] {
  if (!isObj(u)) return undefined;
  return {
    prompt_tokens: num(u.input_tokens), // includes cached tokens
    cached_tokens: num(u.cached_input_tokens) ?? num(u.input_tokens_details?.cached_tokens),
    completion_tokens: num(u.output_tokens), // includes reasoning tokens
  };
}

/**
 * Rollout lines: {timestamp, type: "session_meta" | "turn_context" | "response_item" | "event_msg", payload}.
 * Older rollouts (and plain Responses API item lists) have the items unwrapped, after a {id, timestamp,
 * instructions} header. Consecutive model output items (reasoning, message, tool calls) form one step; tool
 * outputs pair by call_id; token_count events give per-call usage and running totals.
 */
function fromCodex(records: Obj[]): Trajectory {
  const steps: Step[] = [];
  let open: Step | undefined; // agent step still collecting items from the same model call
  let lastAgent: Step | undefined;
  const byCall = new Map<string, Step>();
  let session: Obj = {};
  let model: string | undefined;
  let cwd: unknown;
  let totals: Obj | undefined;
  const wrapped = records.some((r) => CODEX_WRAPPERS.has(r.type) && isObj(r.payload));

  const push = (s: Step) => {
    steps.push(s);
    open = undefined;
  };
  const agentStep = (timestamp?: string): Step => {
    if (!open) {
      open = lastAgent = { source: "agent", model_name: model, timestamp, tool_calls: [], details: [] };
      steps.push(open);
    }
    return open;
  };
  const append = (prev: unknown, text: string) => (prev ? `${textOf(prev)}\n\n${text}` : text);

  records.forEach((r, i) => {
    let kind: string = r.type;
    let p: Obj = r;
    if (CODEX_WRAPPERS.has(kind) && isObj(r.payload)) p = r.payload;
    else if (RESPONSE_ITEMS.has(kind) || kind === "message") kind = "response_item";
    else if (i === 0 && r.type == null && (r.id != null || "instructions" in r)) kind = "session_meta";
    else return;
    const ts = kind === "response_item" && typeof r.timestamp === "string" ? r.timestamp : undefined;

    if (kind === "session_meta") session = isObj(p.meta) ? p.meta : p;
    else if (kind === "turn_context") {
      if (typeof p.model === "string") model = p.model;
      cwd ??= p.cwd;
    } else if (kind === "compacted") push({ source: "summary", message: p.message });
    else if (kind === "event_msg") {
      if (p.type === "token_count" && isObj(p.info)) {
        if (lastAgent && !lastAgent.metrics) {
          lastAgent.metrics = codexUsage(p.info.last_token_usage);
          const reasoning = num(p.info.last_token_usage?.reasoning_output_tokens);
          if (reasoning) lastAgent.details?.push(`reasoning ${reasoning.toLocaleString("en-US")}`);
        }
        if (isObj(p.info.total_token_usage)) totals = p.info.total_token_usage;
        open = undefined; // the next output belongs to a new model call
      } else if (p.type === "turn_aborted") push({ source: "notice", message: `turn aborted: ${p.reason ?? ""}`, flags: { warning: "aborted" } });
      else if (p.type === "error" || p.type === "stream_error")
        push({ source: "notice", message: p.message ?? p.type, flags: { error: p.type === "error" ? "error" : "stream error" } });
    } else {
      // response item
      const type = p.type;
      if (type === "message") {
        if (p.role === "assistant") {
          const s = agentStep(ts);
          s.message = append(s.message, textOf(p.content));
          if (!s.timestamp) s.timestamp = ts;
        } else {
          const text = textOf(p.content);
          const injected = /^\s*<(environment_context|user_instructions|user_shell_command|turn_aborted)\b/.test(text) || text.startsWith("# AGENTS.md");
          const source = p.role === "user" ? (injected ? "meta" : "user") : p.role === "developer" || p.role === "system" ? "system" : String(p.role ?? "message");
          push({ source, message: p.content, timestamp: ts });
        }
      } else if (type === "reasoning") {
        const parts: unknown[] = [...(Array.isArray(p.summary) ? p.summary : []), ...(Array.isArray(p.content) ? p.content : [])];
        const text = parts.map(textOf).filter(Boolean).join("\n\n");
        if (text) {
          const s = agentStep(ts);
          s.reasoning_content = append(s.reasoning_content, text);
        }
      } else if (type === "function_call" || type === "custom_tool_call" || type === "local_shell_call" || type === "web_search_call") {
        const s = agentStep(ts);
        const id = p.call_id ?? p.id;
        const command = Array.isArray(p.action?.command) ? p.action.command.map(String).join(" ") : undefined;
        s.tool_calls!.push({
          tool_call_id: id,
          function_name: type === "local_shell_call" ? "shell" : type === "web_search_call" ? "web_search" : p.name,
          arguments:
            type === "function_call" ? parseArgs(p.arguments) : type === "custom_tool_call" ? p.input : command != null ? { command } : p.action,
        });
        if (typeof id === "string") byCall.set(id, s);
      } else if (type === "function_call_output" || type === "custom_tool_call_output") {
        const s = (typeof p.call_id === "string" && byCall.get(p.call_id)) || lastAgent;
        open = undefined;
        if (!s) return;
        const { content, failed } = codexOutput(p.output);
        addResult(s, content, p.call_id);
        if (failed) flag(s, "error", "tool error");
      }
    }
  });
  finishSteps(steps);
  markEnding(steps);

  const t = sumSteps(steps);
  const git: Obj = isObj(session.git) ? session.git : {};
  const meta: [string, string][] = [];
  if (session.cwd ?? cwd) meta.push(["CWD", String(session.cwd ?? cwd)]);
  if (git.branch) meta.push(["Branch", String(git.branch)]);
  if (session.originator) meta.push(["Originator", String(session.originator)]);
  if (session.timestamp) meta.push(["Started", String(session.timestamp).replace("T", " ").slice(0, 19)]);
  return {
    schema_version: wrapped ? "codex rollout" : "responses items",
    session_id: session.id != null ? String(session.id) : undefined,
    agent: { name: wrapped || session.id != null ? "codex" : undefined, version: session.cli_version, model_name: model },
    steps,
    final_metrics: {
      total_prompt_tokens: num(totals?.input_tokens) ?? t.prompt,
      total_completion_tokens: num(totals?.output_tokens) ?? t.completion,
      total_cached_tokens: num(totals?.cached_input_tokens) ?? t.cached,
      total_steps: steps.length,
    },
    meta,
  };
}

// ---- Gemini CLI (~/.gemini/tmp/<project>/chats/session-*.json) ----

/** Text of a Gemini tool call's result: functionResponse output / error, else its display string. */
function geminiResult(tc: Obj): unknown {
  const parts: unknown[] = Array.isArray(tc.result) ? tc.result : tc.result != null ? [tc.result] : [];
  const texts = parts.map((part) => {
    if (!isObj(part)) return textOf(part);
    const r = part.functionResponse?.response;
    if (isObj(r)) return r.output ?? r.error ?? JSON.stringify(r);
    return textOf(part);
  });
  const text = texts.filter((x) => x !== "" && x != null).map((x) => (typeof x === "string" ? x : JSON.stringify(x))).join("\n");
  return text || (typeof tc.resultDisplay === "string" ? tc.resultDisplay : undefined);
}

/**
 * {sessionId, projectHash, startTime, lastUpdated, summary?, messages: [{id, timestamp, type: "user" | "gemini" |
 * "info" | "warning" | "error", content, model?, thoughts?: [{subject, description}], tokens?: {input, output,
 * cached, thoughts, tool, total}, toolCalls?: [{id, name, args, result, status, resultDisplay}]}]}
 */
function fromGeminiCli(raw: Obj): Trajectory {
  const steps: Step[] = [];
  for (const m of raw.messages as unknown[]) {
    if (!isObj(m)) continue;
    const timestamp = typeof m.timestamp === "string" ? m.timestamp : undefined;
    if (m.type === "gemini") {
      const thoughts: Obj[] = Array.isArray(m.thoughts) ? m.thoughts.filter(isObj) : [];
      const tokens: Obj = isObj(m.tokens) ? m.tokens : {};
      const output = num(tokens.output);
      const thinking = num(tokens.thoughts);
      const step: Step = {
        source: "agent",
        model_name: m.model,
        timestamp,
        message: m.content,
        reasoning_content: thoughts.map((t) => [t.subject && `**${t.subject}**`, t.description].filter(Boolean).join("\n")).join("\n\n") || undefined,
        tool_calls: [],
        metrics: {
          prompt_tokens: num(tokens.input),
          cached_tokens: num(tokens.cached),
          completion_tokens: output != null || thinking != null ? (output ?? 0) + (thinking ?? 0) : undefined,
        },
        details: [thinking && `reasoning ${thinking.toLocaleString("en-US")}`, num(tokens.tool) && `tool ${tokens.tool.toLocaleString("en-US")}`].filter(Boolean) as string[],
      };
      for (const tc of Array.isArray(m.toolCalls) ? m.toolCalls.filter(isObj) : []) {
        step.tool_calls!.push({ tool_call_id: tc.id, function_name: tc.name, arguments: tc.args });
        const result = geminiResult(tc);
        if (result != null) addResult(step, result, tc.id);
        if (tc.status === "error") flag(step, "error", "tool error");
        else if (tc.status === "cancelled" && !step.flags?.error) flag(step, "warning", "cancelled");
      }
      steps.push(step);
    } else if (m.type === "user") steps.push({ source: "user", message: m.content, timestamp });
    else {
      const step: Step = { source: "notice", message: m.content, timestamp };
      if (m.type === "error") flag(step, "error", "error");
      else if (m.type === "warning") flag(step, "warning", "warning");
      steps.push(step);
    }
  }
  finishSteps(steps);
  markEnding(steps);

  const t = sumSteps(steps);
  const meta: [string, string][] = [];
  if (raw.startTime) meta.push(["Started", String(raw.startTime).replace("T", " ").slice(0, 19)]);
  return {
    schema_version: "gemini-cli chat",
    session_id: raw.sessionId != null ? String(raw.sessionId) : undefined,
    task_name: typeof raw.summary === "string" ? raw.summary : undefined,
    agent: { name: "gemini-cli", model_name: steps.find((s) => s.model_name)?.model_name },
    steps,
    final_metrics: {
      total_prompt_tokens: t.prompt,
      total_completion_tokens: t.completion,
      total_cached_tokens: t.cached,
      total_steps: steps.length,
    },
    meta,
  };
}
