import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { epochToIso, normalize } from "../src/client/formats.ts";
import { parseTrajectoryFile, parseTrajectoryText } from "../src/client/parse.ts";
import type { Step, Trajectory } from "../src/client/types.ts";

const load = (name: string): unknown => parseTrajectoryText(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), "utf8"), name);

function convert(name: string): Trajectory {
  const traj = normalize(load(name));
  assert.ok(traj, `${name} should be recognised`);
  return traj;
}

const steps = (t: Trajectory): Step[] => t.steps ?? [];
const agents = (t: Trajectory) => steps(t).filter((s) => s.source === "agent");
const obsText = (s: Step) => (s.observation?.results ?? []).map((r) => String(r.content)).join("\n");
/** Step ids carrying each flag, e.g. { error: [5], complete: [6] }. */
function flagged(t: Trajectory): Record<string, number[]> {
  const out: Record<string, number[]> = {};
  for (const s of steps(t))
    for (const [k, v] of Object.entries(s.flags ?? {})) if (v) (out[k] ??= []).push(s.step_id!);
  return out;
}

describe("normalize", () => {
  it("rejects things that are not trajectories", () => {
    for (const v of [null, 42, "x", [], {}, { foo: 1 }]) assert.equal(normalize(v), null);
  });

  it("skips malformed chat-log tool calls (see fuzz.test.ts for every converter)", () => {
    const t = normalize({ messages: [null, { role: "assistant", tool_calls: [null, { id: "x", function: { name: "bash", arguments: "{" } }] }] });
    assert.deepEqual(t?.steps?.[0].tool_calls, [{ tool_call_id: "x", function_name: "bash", arguments: "{" }]);
  });
});

describe("ATIF", () => {
  it("passes the file through unchanged", () => {
    const raw = load("atif.json");
    assert.equal(normalize(raw), raw);
    const t = convert("atif.json");
    assert.equal(t.schema_version, "ATIF-v1.7");
    assert.equal(steps(t).length, 14);
    assert.equal(t.final_metrics?.total_prompt_tokens, 108677);
  });
});

describe("chat log (messages + llm_calls)", () => {
  const t = convert("chat-log.json");

  it("builds system, task and one step per assistant message", () => {
    assert.deepEqual(
      steps(t).map((s) => s.source),
      ["system", "user", "agent", "agent", "agent"],
    );
    assert.deepEqual(steps(t).map((s) => s.step_id), [1, 2, 3, 4, 5]);
    assert.equal(t.task_name, "conversation 3 · message 7");
    assert.equal(t.agent?.model_name, "deepseek/deepseek-v4.1-flash");
  });

  it("parses tool-call arguments and attaches tool results", () => {
    const [first] = agents(t);
    assert.deepEqual(first.tool_calls, [{ tool_call_id: "c1", function_name: "bash", arguments: { command: "gh pr view 1" } }]);
    assert.equal(first.reasoning_content, "Look at the PR.");
    assert.match(obsText(first), /state: OPEN/);
  });

  it("skips no_choices calls but keeps real calls whose usage and finish_reason are null", () => {
    const m = agents(t).map((s) => [s.metrics?.prompt_tokens, s.metrics?.completion_tokens, s.metrics?.cost_usd]);
    assert.deepEqual(m, [
      [100, 10, 0.1],
      [undefined, undefined, undefined], // iteration 3: usage null, but it did produce this message
      [300, 30, 0.3],
    ]);
    assert.ok(agents(t)[1].details?.includes("llm 2.00s"), "the no-choices call's 9.9s must not be attributed");
    assert.ok(Math.abs((t.final_metrics?.total_cost_usd ?? 0) - 0.4) < 1e-9);
    assert.equal(t.final_metrics?.total_cached_tokens, 300);
  });

  it("uses usage_total for the header totals", () => {
    assert.equal(t.final_metrics?.total_prompt_tokens, 400);
    assert.equal(t.final_metrics?.total_completion_tokens, 40);
  });

  it("flags failed tool calls and the final answer", () => {
    assert.deepEqual(flagged(t), { error: [4], complete: [5] });
    assert.equal(steps(t)[4].flags?.complete, "final answer");
  });

  it("adds run details to the header", () => {
    const meta = Object.fromEntries(t.meta ?? []);
    assert.equal(meta.Channel, "web");
    assert.equal(meta.Duration, "12.5s");
    assert.equal(meta["Prior history"], "2 msgs (not included)");
  });
});

describe("chat log without usage data", () => {
  it("leaves totals undefined instead of reporting 0", () => {
    const t = normalize({ messages: [{ role: "user", content: "hi" }, { role: "assistant", content: "hello" }] })!;
    assert.deepEqual(t.final_metrics, {
      total_prompt_tokens: undefined,
      total_completion_tokens: undefined,
      total_cached_tokens: undefined,
      total_cost_usd: undefined,
      total_steps: 2,
    });
  });
});

describe("Anthropic Messages", () => {
  const t = convert("anthropic.json");

  it("is labelled as Anthropic and keeps the top-level system prompt", () => {
    assert.equal(t.schema_version, "anthropic-messages");
    assert.equal(t.agent?.model_name, "claude-sonnet-4-5");
    assert.deepEqual(steps(t)[0], { source: "system", message: "You are a coding agent.", step_id: 1, flags: {} });
  });

  it("splits content blocks into message, reasoning and tool calls", () => {
    const [first] = agents(t);
    assert.equal(first.message, "Running the tests.");
    assert.equal(first.reasoning_content, "I should run the tests first.");
    assert.deepEqual(first.tool_calls, [{ tool_call_id: "tu1", function_name: "bash", arguments: { command: "pytest -q" } }]);
  });

  it("attaches tool_result blocks and keeps extra user text as its own step", () => {
    const [, second] = agents(t);
    assert.deepEqual(second.observation?.results?.[0].content, [{ type: "text", text: "ok" }]);
    assert.deepEqual(
      steps(t).map((s) => s.source),
      ["system", "user", "agent", "agent", "user", "agent"],
    );
  });

  it("counts cache reads as prompt tokens", () => {
    assert.deepEqual(agents(t)[0].metrics, { prompt_tokens: 950, completion_tokens: 80, cached_tokens: 900, cost_usd: undefined });
    assert.equal(t.final_metrics?.total_prompt_tokens, 3100);
  });

  it("flags is_error results and the final answer", () => {
    assert.deepEqual(flagged(t), { error: [3], complete: [6] });
  });
});

describe("mini-swe-agent v2 (tool calls)", () => {
  const t = convert("mini-v2.traj.json");

  it("reads run info", () => {
    assert.equal(t.task_name, "django__django-11099");
    assert.equal(t.agent?.name, "mini-swe-agent");
    assert.equal(t.agent?.version, "2.4.6");
    assert.equal(t.agent?.model_name, "anthropic/claude-sonnet-4-5");
    assert.equal(t.final_metrics?.total_cost_usd, 0.0421);
    assert.equal(Object.fromEntries(t.meta ?? []).Exit, "Submitted");
  });

  it("reads per-call usage from extra.response", () => {
    assert.deepEqual(agents(t)[0].metrics, { prompt_tokens: 1200, completion_tokens: 40, cached_tokens: 1100, cost_usd: 0.01 });
    assert.equal(agents(t)[0].timestamp, "2025-10-20T22:40:00.000Z");
  });

  it("flags format errors, command exceptions and the exit status", () => {
    assert.deepEqual(flagged(t), { error: [4, 5], complete: [6] });
    assert.equal(steps(t)[3].flags?.error, "format error");
    assert.equal(steps(t)[4].flags?.error, "tool error");
    assert.equal(steps(t)[5].flags?.complete, "Submitted");
  });

  it("does not turn the exit message into a step", () => {
    assert.ok(!steps(t).some((s) => s.source === "exit"));
  });
});

describe("mini-swe-agent v1 (text mode)", () => {
  const t = convert("mini-v1.traj.json");

  it("extracts the bash block as the command and attaches observations", () => {
    const [first, second] = agents(t);
    assert.deepEqual(first.tool_calls, [{ function_name: "bash", arguments: { command: "ls -la" } }]);
    assert.match(obsText(first), /<returncode>0<\/returncode>/);
    assert.equal(second.tool_calls?.length, 2);
  });

  it("flags format errors and a non-submitted exit as a warning", () => {
    assert.deepEqual(flagged(t), { error: [4], warning: [5] });
    assert.equal(steps(t)[4].flags?.warning, "exit: LimitsExceeded");
  });

  it("leaves token totals unset when the file has none", () => {
    assert.equal(t.final_metrics?.total_prompt_tokens, undefined);
    assert.equal(t.final_metrics?.total_cost_usd, 3.01);
  });
});

describe("SWE-agent .traj", () => {
  const t = convert("swe-agent.traj");

  it("reads model and instance from replay_config", () => {
    assert.equal(t.task_name, "sympy__sympy-20590");
    assert.equal(t.agent?.model_name, "claude-3-7-sonnet-20250219");
    assert.equal(t.agent?.version, "1.1.0");
  });

  it("skips demonstrations and uses the first real user message as the task", () => {
    assert.deepEqual(
      steps(t).map((s) => s.source),
      ["system", "user", "agent", "agent", "agent"],
    );
    assert.match(String(steps(t)[1].message), /Symbol instances have __dict__/);
  });

  it("maps thought / action / observation", () => {
    const [first] = agents(t);
    assert.equal(first.message, "Let me find Symbol.");
    assert.deepEqual(first.tool_calls, [{ function_name: "action", arguments: { command: "find_file symbol.py" } }]);
    assert.match(obsText(first), /Found 1 matches/);
    assert.deepEqual(first.extra, { state: { open_file: "n/a", working_dir: "/testbed" } });
  });

  it("flags timeouts and the submitted exit", () => {
    assert.deepEqual(flagged(t), { error: [4], complete: [5] });
  });

  it("uses model_stats for totals", () => {
    assert.equal(t.final_metrics?.total_prompt_tokens, 210000);
    assert.equal(t.final_metrics?.total_completion_tokens, 3100);
    assert.equal(t.final_metrics?.total_cost_usd, 0.53);
  });
});

describe("SWE-agent retry loop (attempts only)", () => {
  const t = convert("swe-agent-attempts.traj");

  it("shows the last attempt", () => {
    assert.equal(agents(t)[0].message, "second try");
    assert.equal(Object.fromEntries(t.meta ?? []).Attempts, "2 (showing last)");
    assert.equal(t.task_name, "pallets__flask-4045");
    assert.deepEqual(flagged(t), { complete: [3] });
  });
});

describe("SWE-agent retry loop with info.best_attempt_idx", () => {
  const raw = load("swe-agent-attempts.traj") as Record<string, unknown>;

  it("shows the chosen attempt even when it is not the last", () => {
    const t = normalize({ ...raw, info: { best_attempt_idx: 0 } })!;
    assert.equal(agents(t)[0].message, "first try");
    assert.equal(Object.fromEntries(t.meta ?? []).Attempts, "2 (showing best, #1)");
    assert.deepEqual(flagged(t), { warning: [3] }); // attempt 1 ended with exit_cost
  });

  it("falls back to the last attempt when the index is out of range", () => {
    const t = normalize({ ...raw, info: { best_attempt_idx: 7 } })!;
    assert.equal(agents(t)[0].message, "second try");
    assert.equal(Object.fromEntries(t.meta ?? []).Attempts, "2 (showing last)");
  });
});

describe("epochToIso", () => {
  it("infers seconds, milliseconds, microseconds and nanoseconds", () => {
    for (const ts of [1761000000, 1761000000000, 1761000000000000, 1761000000000000000])
      assert.equal(epochToIso(ts), "2025-10-20T22:40:00.000Z", String(ts));
    assert.equal(epochToIso(1761000000.5), "2025-10-20T22:40:00.500Z");
  });

  it("returns undefined instead of throwing for unusable values", () => {
    for (const ts of [undefined, NaN, Infinity, 1e30]) assert.equal(epochToIso(ts), undefined, String(ts));
  });

  it("does not let a bad timestamp break conversion", () => {
    const raw = load("mini-v2.traj.json") as { messages: { extra?: { timestamp?: number } }[] };
    raw.messages[2].extra!.timestamp = 1e30;
    const t = normalize(raw);
    assert.equal(agents(t!)[0].timestamp, undefined);
  });
});

describe("every converter", () => {
  it("sets flags on each step, so the viewer's ATIF text heuristics stay off for it", () => {
    for (const file of readdirSync(new URL("./fixtures/", import.meta.url))) {
      if (file === "atif.json") continue;
      assert.ok(steps(convert(file)).every((s) => s.flags), file);
    }
  });
});

describe("parseTrajectoryText", () => {
  it("reads JSON, and JSON Lines as an array of records", () => {
    assert.deepEqual(parseTrajectoryText('{"a":1}'), { a: 1 });
    assert.deepEqual(parseTrajectoryText('{"a":1}\n\n{"b":2}\n'), [{ a: 1 }, { b: 2 }]);
    assert.deepEqual(parseTrajectoryText('{"a":1}', "x.jsonl"), [{ a: 1 }], "a .jsonl name always means records");
    assert.deepEqual(parseTrajectoryText('{"a":1}\r\n{"b":2}', "x.json"), [{ a: 1 }, { b: 2 }]);
  });

  it("skips damaged lines (truncated records, NUL runs left by a crash) and reports them", () => {
    assert.deepEqual(parseTrajectoryFile('{"a":1}\n{"b":', "x.jsonl"), { data: [{ a: 1 }], skipped: [2] });
    assert.deepEqual(parseTrajectoryFile('{"a":1}\n{oops\n{"b":2}', "x.jsonl"), { data: [{ a: 1 }, { b: 2 }], skipped: [2] });
    // A line of NUL bytes, and NULs in front of the record written after them, as in a real Claude Code log.
    assert.deepEqual(parseTrajectoryFile('{"a":1}\n\0\0\0\0\n\0\0{"b":2}\n', "x.jsonl"), { data: [{ a: 1 }, { b: 2 }], skipped: [] });
  });

  it("rejects files where damaged lines are not the exception", () => {
    assert.throws(() => parseTrajectoryText('{"a":1}\n{oops\n{"b":', "x.jsonl"), /line 2 is not valid JSON/);
    assert.throws(() => parseTrajectoryText("hello\nworld\n{}", "x.jsonl"), /line 1 is not valid JSON/);
    assert.throws(() => parseTrajectoryText("{oops", "x.jsonl"), /line 1/);
    assert.throws(() => parseTrajectoryText("\n\n", "x.jsonl"), /no JSON records/);
    assert.throws(() => parseTrajectoryText("{nope"), SyntaxError);
  });
});

describe("JSON arrays / JSON Lines", () => {
  it("reads a bare list of chat messages", () => {
    const t = convert("messages.jsonl");
    assert.deepEqual(steps(t).map((s) => s.source), ["system", "user", "agent"]);
    assert.deepEqual(flagged(t), { complete: [3] });
  });

  it("reads a list with a single chat message", () => {
    const t = normalize([{ role: "user", content: "Hello" }]);
    assert.deepEqual(t?.steps?.map((s) => [s.source, s.message]), [["user", "Hello"]]);
  });

  it("reads a one-line JSONL file holding a whole trajectory", () => {
    assert.equal(normalize([{ steps: [{ source: "user", message: "x" }] }])?.steps?.length, 1);
  });

  it("rejects record lists it doesn't recognise", () => {
    for (const v of [[1, 2], [{ foo: 1 }, { bar: 2 }], [null]]) assert.equal(normalize(v), null);
  });
});

describe("Claude Code session (.jsonl)", () => {
  const t = convert("claude-code.jsonl");

  it("reads session info and the title", () => {
    assert.equal(t.schema_version, "claude-code session");
    assert.equal(t.session_id, "11111111-2222-3333-4444-555555555555");
    assert.equal(t.task_name, "Add --version flag", "the ai-title wins over an older summary");
    assert.deepEqual(t.agent, { name: "claude-code", version: "2.1.0", model_name: "claude-sonnet-4-5" });
    assert.deepEqual(t.meta, [
      ["CWD", "/work/demo"],
      ["Branch", "main"],
      ["Not shown", "1 from rewound branches, 1 from subagents (lines)"],
    ]);
  });

  it("follows the thread through compaction, dropping rewound branches, sidechains and attachments", () => {
    assert.deepEqual(
      steps(t).map((s) => s.source),
      ["user", "agent", "agent", "user", "meta", "notice", "summary", "user", "agent", "user", "agent"],
    );
    assert.ok(!steps(t).some((s) => /Abandoned|subagent/.test(String(s.message))));
  });

  it("merges a streamed reply into one step, with parallel tool results attached", () => {
    const [first] = agents(t);
    assert.equal(first.message, "Let me look at the code.");
    assert.equal(first.reasoning_content, "Look at the CLI first.");
    assert.deepEqual(first.tool_calls?.map((c) => c.function_name), ["Read", "Bash"]);
    assert.deepEqual(first.observation?.results?.map((r) => r.source_call_id), ["toolu_a", "toolu_b"]);
    assert.deepEqual(first.metrics, { prompt_tokens: 153, completion_tokens: 60, cached_tokens: 100, cost_usd: undefined });
    assert.equal(first.timestamp, "2026-01-02T10:00:02.000Z");
  });

  it("timestamps every step", () => {
    assert.ok(steps(t).every((s) => s.timestamp), JSON.stringify(steps(t).map((s) => s.timestamp)));
  });

  it("flags tool errors, interrupts, API errors and the final answer", () => {
    assert.deepEqual(flagged(t), { error: [2, 3, 9], warning: [4], complete: [11] });
  });
});

describe("Claude Code stream-json", () => {
  const t = convert("claude-stream.jsonl");

  it("skips subagent lines and reads the result line", () => {
    assert.equal(t.schema_version, "claude-code stream-json");
    assert.equal(agents(t).length, 2);
    assert.match(JSON.stringify(agents(t)[0].observation), /test_cli\.py/);
    assert.equal(t.final_metrics?.total_cost_usd, 0.0123);
    assert.equal(t.session_id, "sess-stream");
    assert.deepEqual(flagged(t), { complete: [2] });
    assert.ok(t.meta?.some(([k, v]) => k === "Duration" && v === "4.2s"));
  });
});

describe("Claude Code stream-json failure", () => {
  const run = (result: Record<string, unknown>) =>
    normalize([
      { type: "assistant", message: { id: "m", role: "assistant", content: [{ type: "text", text: "trying" }] } },
      { type: "result", ...result },
    ])?.steps?.[0].flags;

  it("shows an is_error result as an error, whatever its subtype", () => {
    assert.deepEqual(run({ subtype: "error_during_execution", is_error: true }), { error: "exit: error_during_execution" });
    assert.deepEqual(run({ subtype: "success", is_error: true }), { error: "exit: error" });
  });

  it("keeps non-error endings as before", () => {
    assert.deepEqual(run({ subtype: "success", is_error: false }), { complete: "success" });
    assert.deepEqual(run({ subtype: "error_max_turns", is_error: false }), { warning: "exit: error_max_turns" });
  });
});

describe("Codex CLI rollout", () => {
  const t = convert("codex-rollout.jsonl");

  it("reads session meta and model", () => {
    assert.equal(t.schema_version, "codex rollout");
    assert.equal(t.session_id, "0199-codex");
    assert.deepEqual(t.agent, { name: "codex", version: "0.50.0", model_name: "gpt-5-codex" });
  });

  it("separates injected context from the real prompt", () => {
    assert.deepEqual(steps(t).map((s) => s.source), ["system", "meta", "user", "agent", "agent", "agent"]);
  });

  it("groups reasoning and tool calls into steps and pairs outputs by call_id", () => {
    const [run, patch] = agents(t);
    assert.equal(run.reasoning_content, "**Running tests**");
    assert.deepEqual(run.tool_calls?.[0], {
      tool_call_id: "call_1",
      function_name: "shell",
      arguments: { command: ["bash", "-lc", "pytest -q"], workdir: "/work/demo" },
    });
    assert.match(obsText(run), /1 failed/);
    assert.match(String(patch.tool_calls?.[0].arguments), /\*\*\* Begin Patch/);
    assert.equal(obsText(patch), "Success. Updated cli.py\n", "legacy JSON output is unwrapped");
  });

  it("uses token_count events for per-call and total usage", () => {
    assert.deepEqual(agents(t).map((s) => s.metrics?.prompt_tokens), [1000, 1200, 1300]);
    assert.equal(t.final_metrics?.total_prompt_tokens, 3500);
    assert.equal(t.final_metrics?.total_cached_tokens, 3000);
    assert.equal(t.final_metrics?.total_completion_tokens, 140);
  });

  it("flags a non-zero exit code and the final answer", () => {
    assert.deepEqual(flagged(t), { error: [4], complete: [6] });
  });
});

describe("Codex tool output headers", () => {
  const run = (output: string) => {
    const t = normalize([
      { type: "function_call", name: "shell", arguments: "{}", call_id: "c" },
      { type: "function_call_output", call_id: "c", output },
    ]);
    return t?.steps?.[0].flags?.error;
  };

  it("finds the exit code on any header line, not only the first", () => {
    assert.equal(run("Wall time: 0.1 seconds\nExit code: 1\nOutput:\n1 failed"), "tool error");
    assert.equal(run("Exit code: 2\nOutput:\n"), "tool error");
    assert.equal(run("Wall time: 0.1 seconds\nExit code: 0\nOutput:\nok"), undefined);
  });
});

describe("Codex legacy rollout / Responses API items", () => {
  it("reads unwrapped items after the header", () => {
    const t = convert("codex-legacy.jsonl");
    assert.equal(t.session_id, "legacy-1");
    assert.deepEqual(steps(t).map((s) => s.source), ["user", "agent", "agent"]);
    assert.deepEqual(agents(t)[0].tool_calls?.[0].arguments, { command: "ls -la" });
    assert.equal(obsText(agents(t)[0]), "a.txt\nb.txt\n");
    assert.deepEqual(flagged(t), { complete: [3] });
  });
});

describe("Gemini CLI chat", () => {
  const t = convert("gemini-cli.json");

  it("maps messages, thoughts and tool calls", () => {
    assert.equal(t.schema_version, "gemini-cli chat");
    assert.equal(t.agent?.model_name, "gemini-2.5-pro");
    assert.deepEqual(steps(t).map((s) => s.source), ["user", "agent", "notice", "agent"]);
    const [first] = agents(t);
    assert.match(String(first.reasoning_content), /Reading the file/);
    assert.deepEqual(first.tool_calls?.map((c) => c.function_name), ["read_file", "run_shell_command"]);
    assert.deepEqual(first.observation?.results?.map((r) => r.content), ["print('hi')\n", "No such file"]);
  });

  it("counts thought tokens as completion tokens", () => {
    assert.deepEqual(agents(t)[0].metrics, { prompt_tokens: 5000, cached_tokens: 4000, completion_tokens: 140 });
    assert.equal(t.final_metrics?.total_prompt_tokens, 10200);
  });

  it("flags failed tool calls and the final answer", () => {
    assert.deepEqual(flagged(t), { error: [2], complete: [4] });
  });
});
