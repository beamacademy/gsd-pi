import { spawn } from "node:child_process";
import type {
	Api,
	AssistantMessage,
	AssistantMessageEventStream,
	Context,
	Message,
	Model,
	ModelThinkingLevel,
	SimpleStreamOptions,
	TextContent,
	ToolCall,
} from "@gsd/pi-ai";
import { createAssistantMessageEventStream } from "@gsd/pi-ai";
import { gsdToolBaseName, isCursorBridgedGsdTool } from "../cursor-cli/bridged-tools.js";

const ZERO_USAGE = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
};

export type GoogleCliProviderId = "google-gemini-cli" | "google-antigravity";

export interface GoogleCliRunPlan {
	command: string;
	args: string[];
	stdin?: string;
}

interface CliRunResult {
	stdout: string;
	stderr: string;
	code: number | null;
	signal: NodeJS.Signals | null;
}

export interface GoogleCliStreamOptions extends SimpleStreamOptions {
	_googleCliRunnerForTest?: (plan: GoogleCliRunPlan, options: SimpleStreamOptions | undefined) => Promise<CliRunResult>;
}

const WINDOWS_CHILD_ENV_KEYS = new Set([
	"ALLUSERSPROFILE",
	"APPDATA",
	"COMSPEC",
	"COMMONPROGRAMFILES",
	"COMMONPROGRAMFILES(X86)",
	"FORCE_COLOR",
	"HOME",
	"HOMEDRIVE",
	"HOMEPATH",
	"LANG",
	"LC_ALL",
	"LOCALAPPDATA",
	"NODE_EXTRA_CA_CERTS",
	"NO_COLOR",
	"NO_PROXY",
	"PATHEXT",
	"PATH",
	"PROGRAMDATA",
	"PROGRAMFILES",
	"PROGRAMFILES(X86)",
	"SSL_CERT_FILE",
	"SYSTEMROOT",
	"TEMP",
	"TERM",
	"TMP",
	"TMPDIR",
	"USER",
	"USERNAME",
	"USERPROFILE",
	"WINDIR",
	"XDG_CACHE_HOME",
	"XDG_CONFIG_HOME",
	"HTTP_PROXY",
	"HTTPS_PROXY",
]);

const WINDOWS_CHILD_ENV_PREFIXES = [
	"AGY_",
	"ANTIGRAVITY_",
	"CLOUDSDK_",
	"GEMINI_",
	"GOOGLE_",
];

export function buildGoogleCliChildEnv(
	env: NodeJS.ProcessEnv = process.env,
	platform: NodeJS.Platform = process.platform,
): NodeJS.ProcessEnv {
	if (platform !== "win32") return env;

	const childEnv: NodeJS.ProcessEnv = {};
	for (const [key, value] of Object.entries(env)) {
		if (typeof value !== "string") continue;
		const upperKey = key.toUpperCase();
		if (
			WINDOWS_CHILD_ENV_KEYS.has(upperKey) ||
			WINDOWS_CHILD_ENV_PREFIXES.some((prefix) => upperKey.startsWith(prefix))
		) {
			childEnv[key] = value;
		}
	}
	return childEnv;
}

function textBlocks(content: (TextContent | { type: string })[]): string {
	return content
		.map((block) => block.type === "text" ? (block as TextContent).text : `[${block.type} omitted]`)
		.join("\n");
}

function messageToText(message: Message): string {
	if (message.role === "user") {
		const content = typeof message.content === "string" ? message.content : textBlocks(message.content);
		return `User:\n${content}`;
	}

	if (message.role === "assistant") {
		const text = message.content
			.map((block) => {
				if (block.type === "text") return block.text;
				if (block.type === "thinking") return `[thinking omitted]`;
				if (block.type === "toolCall") return `[tool call: ${block.name}]`;
				if (block.type === "serverToolUse") return `[server tool: ${block.name}]`;
				if (block.type === "webSearchResult") return `[web search result omitted]`;
				return `[${(block as { type: string }).type} omitted]`;
			})
			.join("\n");
		return `Assistant:\n${text}`;
	}

	if (message.role === "toolResult") {
		const content = typeof message.content === "string" ? message.content : textBlocks(message.content);
		return `Tool result (${message.toolName}):\n${content}`;
	}

	return `System:\n${typeof message.content === "string" ? message.content : textBlocks(message.content)}`;
}

export function buildGoogleCliPrompt(context: Context, provider: GoogleCliProviderId = "google-gemini-cli"): string {
	const parts: string[] = [];

	if (context.systemPrompt?.trim()) {
		parts.push(`System instructions:\n${context.systemPrompt.trim()}`);
	}

	if (context.messages.length > 0) {
		parts.push(context.messages.map(messageToText).join("\n\n"));
	}

	if (context.tools?.length) {
		const names = context.tools.map((tool) => tool.name);
		if (provider === "google-antigravity") {
			const bridged = names.filter((name) => isCursorBridgedGsdTool(name));
			parts.push(
				`The external Antigravity agent may execute its own tools. ` +
				`GSD lifecycle tools bridged to the local host: ${bridged.join(", ") || "(none)"}. ` +
				(bridged.length > 0
					? `To invoke one, emit exactly one final envelope in this form: ` +
						`<gsd_tool_call>{"name":"gsd_task_complete","arguments":{...}}</gsd_tool_call>. ` +
						`Use a bridged tool name and its real arguments; GSD removes the envelope and executes it locally. `
					: "") +
				`Requested GSD tools: ${names.join(", ")}`,
			);
		} else {
			parts.push(
				`Available local GSD tools were not forwarded to this external CLI bridge. ` +
				`If you need to act, use the CLI's own tools or ask the user to switch to a provider with native tool-call support. ` +
				`Requested GSD tools: ${names.join(", ")}`,
			);
		}
	}

	return parts.join("\n\n").trim();
}

function buildAssistantMessage(
	model: Model<Api>,
	text: string,
	stopReason: AssistantMessage["stopReason"] = "stop",
	errorMessage?: string,
): AssistantMessage {
	return {
		role: "assistant",
		content: text ? [{ type: "text", text }] : [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: { ...ZERO_USAGE, cost: { ...ZERO_USAGE.cost } },
		stopReason,
		...(errorMessage ? { errorMessage } : {}),
		timestamp: Date.now(),
	};
}

function extractGeminiJsonResponse(raw: string): string {
	const trimmed = raw.trim();
	if (!trimmed) return "";

	try {
		const parsed = JSON.parse(trimmed) as Record<string, unknown>;
		for (const key of ["response", "text", "content", "message"]) {
			const value = parsed[key];
			if (typeof value === "string") return value;
		}
		return JSON.stringify(parsed, null, 2);
	} catch {
		return trimmed;
	}
}

function commandForProvider(provider: GoogleCliProviderId): string {
	return provider === "google-gemini-cli" ? "gemini" : "agy";
}

function argsForProvider(provider: GoogleCliProviderId, modelId: string, prompt?: string, reasoning?: ModelThinkingLevel): string[] {
	if (provider === "google-gemini-cli") {
		const args = prompt === undefined ? ["--output-format", "json"] : ["-p", prompt, "--output-format", "json"];
		if (modelId !== "default") args.unshift("-m", modelId);
		return args;
	}

	const args = prompt === undefined ? [] : ["-p", prompt];
	if (reasoning && reasoning !== "off" && !/-(?:none|low|medium|high|xhigh|max)$/.test(modelId)) {
		args.unshift("--effort", reasoning === "minimal" ? "none" : reasoning);
	}
	if (modelId !== "default") args.unshift("--model", modelId);
	return args;
}

export function buildGoogleCliSpawnInvocation(
	command: string,
	args: string[],
	platform: NodeJS.Platform = process.platform,
): Omit<GoogleCliRunPlan, "stdin"> {
	if (platform === "win32") {
		return { command: "cmd", args: ["/c", command, ...args] };
	}
	return { command, args };
}

export function buildGoogleCliRunPlan(
	provider: GoogleCliProviderId,
	modelId: string,
	prompt: string,
	platform: NodeJS.Platform = process.platform,
	reasoning?: ModelThinkingLevel,
): GoogleCliRunPlan {
	const pipePrompt = platform === "win32";
	const args = argsForProvider(provider, modelId, pipePrompt ? undefined : prompt, reasoning);
	return {
		...buildGoogleCliSpawnInvocation(commandForProvider(provider), args, platform),
		...(pipePrompt ? { stdin: prompt } : {}),
	};
}

function runCli(plan: GoogleCliRunPlan, options?: SimpleStreamOptions): Promise<CliRunResult> {
	return new Promise((resolve, reject) => {
		const child = spawn(plan.command, plan.args, {
			cwd: options?.cwd || process.cwd(),
			env: buildGoogleCliChildEnv(),
			stdio: [plan.stdin === undefined ? "ignore" : "pipe", "pipe", "pipe"],
		});

		let stdout = "";
		let stderr = "";
		let settled = false;

		const settle = (fn: () => void) => {
			if (settled) return;
			settled = true;
			options?.signal?.removeEventListener("abort", onAbort);
			fn();
		};

		const onAbort = () => {
			child.kill("SIGTERM");
			settle(() => reject(new Error("Request was aborted")));
		};

		if (options?.signal?.aborted) {
			onAbort();
			return;
		}
		options?.signal?.addEventListener("abort", onAbort);

		if (plan.stdin !== undefined) {
			child.stdin?.on("error", () => {});
			child.stdin?.end(plan.stdin);
		}

		child.stdout!.setEncoding("utf8");
		child.stderr!.setEncoding("utf8");
		child.stdout!.on("data", (chunk) => {
			stdout += chunk;
		});
		child.stderr!.on("data", (chunk) => {
			stderr += chunk;
		});

		child.on("error", (error) => {
			settle(() => reject(error));
		});

		child.on("close", (code, signal) => {
			settle(() => resolve({ stdout, stderr, code, signal }));
		});
	});
}

function emitText(stream: AssistantMessageEventStream, message: AssistantMessage, text: string): void {
	stream.push({ type: "start", partial: { ...message, content: [] } });
	if (text) {
		stream.push({ type: "text_start", contentIndex: 0 });
		stream.push({ type: "text_delta", contentIndex: 0, delta: text });
		stream.push({ type: "text_end", contentIndex: 0, content: text });
	}
	message.content.forEach((block, index) => {
		if (block.type !== "toolCall") return;
		stream.push({ type: "toolcall_start", contentIndex: index });
		stream.push({ type: "toolcall_end", contentIndex: index, toolCall: block });
	});
	stream.push({ type: "done", reason: "stop", message });
	stream.end(message);
}

function parseAntigravityOutput(output: string): { text: string; toolCalls: ToolCall[] } {
	const open = "<gsd_tool_call>";
	const close = "</gsd_tool_call>";
	const toolCalls: ToolCall[] = [];
	let text = "";
	let rest = output;
	for (;;) {
		const start = rest.indexOf(open);
		if (start < 0) return { text: text + rest, toolCalls };
		text += rest.slice(0, start);
		const end = rest.indexOf(close, start + open.length);
		if (end < 0) throw new Error(`invalid google-antigravity GSD lifecycle envelope: missing ${close}`);
		const payload = rest.slice(start + open.length, end);
		let parsed: unknown;
		try {
			parsed = JSON.parse(payload);
		} catch (error) {
			throw new Error(`invalid google-antigravity GSD lifecycle envelope: ${error instanceof Error ? error.message : String(error)}`);
		}
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
			throw new Error("invalid google-antigravity GSD lifecycle envelope: payload must be a JSON object");
		}
		const value = parsed as Record<string, unknown>;
		if (typeof value.name !== "string" || !value.name) {
			throw new Error("invalid google-antigravity GSD lifecycle envelope: missing tool name");
		}
		const name = gsdToolBaseName(value.name);
		if (!isCursorBridgedGsdTool(name)) throw new Error(`tool unsupported under google-antigravity: ${value.name}`);
		const args = value.arguments ?? value.input;
		if (!args || typeof args !== "object" || Array.isArray(args)) {
			throw new Error(`invalid google-antigravity GSD lifecycle envelope: missing arguments for ${name}`);
		}
		toolCalls.push({ type: "toolCall", id: `google_gsd_${Date.now()}_${toolCalls.length}`, name, arguments: args as Record<string, unknown> });
		rest = rest.slice(end + close.length);
	}
}

function isGeminiCliDeprecatedCliOutput(text: string): boolean {
	return (
		/IneligibleTierError/i.test(text)
		|| /UNSUPPORTED_CLIENT/i.test(text)
		|| /no longer supported for Gemini Code Assist for individuals/i.test(text)
		|| /migrate to the Antigravity suite/i.test(text)
	);
}

const GEMINI_CLI_DEPRECATION_HINT =
	"Gemini CLI is no longer supported for individual users. Install Antigravity CLI " +
	"(curl -fsSL https://antigravity.google/cli/install.sh | bash), run `agy` to authenticate, " +
	"then use /login → Antigravity or restart GSD to auto-migrate.";

function formatGoogleCliError(detail: string, provider: GoogleCliProviderId): string {
	if (provider === "google-gemini-cli" && isGeminiCliDeprecatedCliOutput(detail)) {
		return `${detail}\n\n${GEMINI_CLI_DEPRECATION_HINT}`;
	}
	return detail;
}

function emitError(stream: AssistantMessageEventStream, model: Model<Api>, error: unknown): void {
	const message = error instanceof Error ? error.message : String(error);
	const output = buildAssistantMessage(model, "", "error", message);
	stream.push({ type: "error", reason: "error", error: output });
	stream.end(output);
}

export function streamViaGoogleCli(
	model: Model<Api>,
	context: Context,
	options?: GoogleCliStreamOptions,
): AssistantMessageEventStream {
	const stream = createAssistantMessageEventStream();
	const provider = model.provider as GoogleCliProviderId;

	queueMicrotask(async () => {
		try {
			const prompt = buildGoogleCliPrompt(context, provider);
			const plan = buildGoogleCliRunPlan(provider, model.id, prompt, process.platform, options?.reasoning);
			const result = await (options?._googleCliRunnerForTest ?? runCli)(plan, options);

			if (result.code !== 0) {
				const detail = (result.stderr || result.stdout || `CLI exited with code ${result.code}`).trim();
				throw new Error(formatGoogleCliError(detail, provider));
			}

			const output = provider === "google-gemini-cli"
				? extractGeminiJsonResponse(result.stdout)
				: result.stdout.trim();
			const { text, toolCalls } = provider === "google-antigravity"
				? parseAntigravityOutput(output)
				: { text: output, toolCalls: [] };
			const message = buildAssistantMessage(model, text);
			message.content.push(...toolCalls);
			emitText(stream, message, text);
		} catch (error) {
			emitError(stream, model, error);
		}
	});

	return stream;
}
