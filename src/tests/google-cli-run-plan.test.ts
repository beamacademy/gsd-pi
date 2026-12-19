import test from "node:test";
import assert from "node:assert/strict";
import type { ModelThinkingLevel } from "@gsd/pi-ai";
import { agentLoop } from "@gsd/pi-agent-core";
import { buildGoogleCliPrompt, buildGoogleCliRunPlan, streamViaGoogleCli } from "../resources/extensions/google-cli/stream-adapter.ts";
import { GOOGLE_ANTIGRAVITY_MODELS } from "../resources/extensions/google-cli/models.ts";

test("antigravity uses --model and passes the requested effort", () => {
	assert.deepEqual(
		buildGoogleCliRunPlan("google-antigravity", "gemini-4-neon", "hello", "linux", "high"),
		{ command: "agy", args: ["--model", "gemini-4-neon", "--effort", "high", "-p", "hello"] },
	);
});

test("antigravity omits --effort for effort-suffixed model ids", () => {
	for (const suffix of ["none", "low", "medium", "high", "xhigh", "max"]) {
		assert.deepEqual(
			buildGoogleCliRunPlan("google-antigravity", `gemini-4-neon-${suffix}`, "hello", "linux", "medium"),
			{ command: "agy", args: ["--model", `gemini-4-neon-${suffix}`, "-p", "hello"] },
		);
	}
});

test("antigravity lists selectable base models with default metadata", () => {
	assert.deepEqual(GOOGLE_ANTIGRAVITY_MODELS.map(({ id }) => id), [
		"default", "gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen", "claude-opus-5-5",
		"claude-sonnet-5-5", "gemini-pro-orchestrator-neon", "gemini-pro-orchestrator",
	]);
	for (const model of GOOGLE_ANTIGRAVITY_MODELS) {
		assert.deepEqual(
			{ reasoning: model.reasoning, input: model.input, cost: model.cost, contextWindow: model.contextWindow, maxTokens: model.maxTokens },
			{ reasoning: true, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 1_000_000, maxTokens: 65_536 },
		);
	}
	assert.equal(GOOGLE_ANTIGRAVITY_MODELS.at(-1)?.name, "Orchestrator (Carbon)");
});

test("antigravity maps every pi thinking level to a supported effort", () => {
	const levels: [ModelThinkingLevel, string | undefined][] = [
		["off", undefined],
		["minimal", "none"],
		["low", "low"],
		["medium", "medium"],
		["high", "high"],
		["xhigh", "xhigh"],
		["max", "max"],
	];
	for (const [level, effort] of levels) {
		const args = buildGoogleCliRunPlan("google-antigravity", "default", "hello", "linux", level).args;
		assert.deepEqual(args, effort ? ["--effort", effort, "-p", "hello"] : ["-p", "hello"]);
	}
});

test("antigravity omits model and effort flags for default model and undefined reasoning", () => {
	assert.deepEqual(buildGoogleCliRunPlan("google-antigravity", "default", "hello", "linux"), {
		command: "agy", args: ["-p", "hello"],
	});
});

test("gemini-cli retains -m and ignores reasoning", () => {
	assert.deepEqual(buildGoogleCliRunPlan("google-gemini-cli", "gemini-2.5-pro", "hello", "linux", "high"), {
		command: "gemini", args: ["-m", "gemini-2.5-pro", "-p", "hello", "--output-format", "json"],
	});
});

const bridgeContext = {
	systemPrompt: "Complete the unit.", messages: [{ role: "user", content: "Implement T03" }],
	tools: ["gsd_task_complete", "gsd_complete_task", "gsd_task_recovery_resume", "gsd_exec"].map((name) => ({ name })),
} as any;
const bridgeModel = {
	id: "default", api: "google-antigravity", provider: "google-antigravity",
} as any;

test("antigravity prompt describes only the bridged lifecycle tools and envelope", () => {
	const prompt = buildGoogleCliPrompt(bridgeContext, "google-antigravity");
	assert.match(prompt, /GSD lifecycle tools bridged to the local host: gsd_task_complete, gsd_complete_task, gsd_task_recovery_resume/);
	assert.match(prompt, /<gsd_tool_call>\{"name":"gsd_task_complete","arguments":\{\.\.\.\}\}<\/gsd_tool_call>/);
	assert.doesNotMatch(prompt.split(". To invoke")[0], /gsd_exec/);
});

async function antigravityEvents(chunks: string[]) {
	const stream = streamViaGoogleCli(bridgeModel, bridgeContext, {
		_googleCliRunnerForTest: async () => ({ stdout: chunks.join(""), stderr: "", code: 0, signal: null }),
	} as any);
	const events = [];
	for await (const event of stream) events.push(event);
	return events;
}

test("antigravity final envelope becomes one local tool call and is hidden from text", async () => {
	const events = await antigravityEvents(['Implemented.\n<gsd_tool_call>{"name":"gsd_task_complete","arguments":{"taskId":"T03"}}</gsd_tool_call>']);
	const done = events.find((event) => event.type === "done");
	assert.ok(done && done.type === "done");
	assert.deepEqual(done.message.content.filter((block) => block.type === "toolCall").map((block) => ({ name: block.name, arguments: block.arguments })), [
		{ name: "gsd_task_complete", arguments: { taskId: "T03" } },
	]);
	assert.equal(done.message.content.filter((block) => block.type === "text").map((block) => block.text).join(""), "Implemented.\n");
});

test("antigravity lifecycle envelope executes the host completion tool", async () => {
	let executed: Record<string, unknown> | undefined;
	const completionTool = {
		name: "gsd_task_complete", label: "Complete task", description: "Complete the active task",
		parameters: { type: "object", properties: { taskId: { type: "string" } }, required: ["taskId"] },
		async execute(_id: string, args: Record<string, unknown>) {
			executed = args;
			return { content: [{ type: "text", text: "Task staged" }], details: {}, terminate: true };
		},
	};
	const stream = agentLoop(
		[{ role: "user", content: "Implement T03", timestamp: Date.now() }],
		{ messages: [], tools: [completionTool as any] },
		{ model: bridgeModel, convertToLlm: (messages) => messages as any },
		undefined,
		(_model, context) => streamViaGoogleCli(bridgeModel, context, {
			_googleCliRunnerForTest: async () => ({
				stdout: '<gsd_tool_call>{"name":"gsd_task_complete","arguments":{"taskId":"T03"}}</gsd_tool_call>',
				stderr: "", code: 0, signal: null,
			}),
		}),
	);
	const events = [];
	for await (const event of stream) events.push(event);
	assert.deepEqual(executed, { taskId: "T03" });
	assert.ok(events.some((event) => event.type === "tool_execution_end" && event.toolName === "gsd_task_complete"));
});

test("antigravity parses an envelope split across stdout chunks", async () => {
	const events = await antigravityEvents(['Done.\n<gsd_tool_', 'call>{"name":"gsd_complete_task","arguments":{"taskId":"T03"}}</gsd_', 'tool_call>']);
	const done = events.find((event) => event.type === "done");
	assert.ok(done && done.type === "done");
	assert.equal(done.message.content.filter((block) => block.type === "toolCall").length, 1);
});

test("antigravity refuses an unbridged GSD envelope", async () => {
	const events = await antigravityEvents(['<gsd_tool_call>{"name":"gsd_exec","arguments":{"command":"ls"}}</gsd_tool_call>']);
	const error = events.find((event) => event.type === "error");
	assert.ok(error && error.type === "error");
	assert.match(error.error.errorMessage ?? "", /tool unsupported under google-antigravity: gsd_exec/);
});

test("antigravity reports a malformed lifecycle envelope", async () => {
	const events = await antigravityEvents(['<gsd_tool_call>{bad JSON}</gsd_tool_call>']);
	const error = events.find((event) => event.type === "error");
	assert.ok(error && error.type === "error");
	assert.match(error.error.errorMessage ?? "", /invalid google-antigravity GSD lifecycle envelope/);
});

test("antigravity handles two envelopes like cursor-agent", async () => {
	const events = await antigravityEvents([
		'<gsd_tool_call>{"name":"gsd_task_complete","arguments":{"taskId":"T03"}}</gsd_tool_call>',
		'<gsd_tool_call>{"name":"gsd_task_recovery_resume","arguments":{"recoveryActionId":"R01"}}</gsd_tool_call>',
	]);
	const done = events.find((event) => event.type === "done");
	assert.ok(done && done.type === "done");
	assert.deepEqual(done.message.content.filter((block) => block.type === "toolCall").map((block) => block.name), [
		"gsd_task_complete", "gsd_task_recovery_resume",
	]);
});
