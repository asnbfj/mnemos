/**
 * Built-in `agent-memory` extension for Pi.
 *
 * Connects Pi's session lifecycle, context assembly, tool observations, and compaction hook
 * to the deterministic, non-LLM SQLite memory engine (`memory.bridge`).
 */

import { createHash, randomUUID } from "node:crypto";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { getAgentDir } from "../../config.ts";
import type { ExtensionCommandContext, ExtensionContext, ExtensionFactory } from "../../core/extensions/types.ts";
import type { CustomMessage } from "../../core/messages.ts";
import {
	AgentMemoryBridge,
	AgentMemoryError,
	defaultWorkspaceName,
	loadOrCreateProfileToken,
	resolveEngineDir,
} from "./bridge.ts";
import { type ConversationTurn, recordConversationHistory } from "./conversation.ts";
import {
	AGENT_MEMORY_CUSTOM_TYPE,
	buildCompactionCheckpointProposal,
	buildEvictedFixProposal,
	buildFixVerifiedProposal,
	buildMemoryCompaction,
	type ExtractedSignals,
	extractModuleDir,
	extractPromptSignals,
	extractToolSignals,
	foregroundSignals,
	formatRecallContext,
	isReadOnlyShellCommand,
	isVerificationCommand,
	matchFrozenTask,
	type StagedProposalDraft,
	taskPromptSignals,
} from "./signals.ts";
import { type AgentMemoryToolRuntime, createAgentMemoryTools } from "./tools.ts";
import type {
	AgentMemoryExtensionOptions,
	AuditResult,
	ConversationMemoryScope,
	DecideResult,
	ForgetResult,
	LinkResult,
	MemoryIdentity,
	MemoryRelation,
	MemoryRole,
	MemoryRun,
	ObserveResult,
	PolicyActivationResult,
	ProgressResult,
	ProposalsListResult,
	ProposeResult,
	RecallPacket,
	ReplayCase,
	ReplayReport,
	RunsResult,
	StoredProposalStatus,
	TrainResult,
} from "./types.ts";

export {
	AgentMemoryBridge,
	AgentMemoryError,
	defaultWorkspaceName,
	loadOrCreateProfileToken,
	resolveEngineDir,
} from "./bridge.ts";
export {
	buildConversationMemoryRecords,
	type ConversationMemoryRecord,
	type ConversationMemoryValue,
	type ConversationRole,
	type ConversationTurn,
	recordConversationHistory,
} from "./conversation.ts";
export {
	AGENT_MEMORY_CUSTOM_TYPE,
	buildCompactionCheckpointProposal,
	buildFixVerifiedProposal,
	buildMemoryCompaction,
	type CompactionCheckpointProposalInput,
	type ExtractedSignals,
	type ExtractedToolSignals,
	extractErrorIdentifiers,
	extractModuleDir,
	extractPromptSignals,
	extractToolSignals,
	type FixVerifiedProposalInput,
	formatRecallContext,
	isReadOnlyShellCommand,
	isVerificationCommand,
	normalizeToolPath,
	type StagedProposalDraft,
	type StagedProposalValue,
} from "./signals.ts";
export { type AgentMemoryToolRuntime, createAgentMemoryTools, MEMORY_TOOL_NAMES } from "./tools.ts";
export type {
	AgentMemoryExtensionOptions,
	AuditResult,
	BridgePingResult,
	ConversationMemoryScope,
	DecideResult,
	FeedbackResult,
	ForgetResult,
	LinkResult,
	MemoryFeedbackStage,
	MemoryIdentity,
	MemoryKind,
	MemoryPathNode,
	MemoryProcessorMode,
	MemoryReadDetail,
	MemoryRelation,
	MemoryRole,
	MemoryRun,
	MemoryScope,
	ObserveResult,
	PolicyActivationResult,
	PolicySample,
	ProgressResult,
	ProposalCandidate,
	ProposalsListResult,
	ProposeResult,
	ReadResult,
	RecalledMemoryItem,
	RecallPacket,
	RememberResult,
	ReplayCase,
	ReplayReport,
	ReplayRow,
	ReplaySideReport,
	RunMemoryItem,
	RunsResult,
	StoredProposal,
	StoredProposalStatus,
	TrainResult,
	WorkingEntry,
} from "./types.ts";

const DEFAULT_BUDGET_TOKENS = 1024;
const DEFAULT_CAP = 4096;
const DEFAULT_HOPS = 2;
const DEFAULT_BRANCH = 10;
const DEFAULT_VISITS = 100;
const DEFAULT_HALF_LIFE = 4;
const DEFAULT_ZERO_DECAY_TURN_LIMIT = 4;
const DEFAULT_MODULE_SWITCH_STREAK = 2;
const DEFAULT_MODULE_SWITCH_STEPS = 2;
const READ_ONLY_EXPLORATION_TOOLS = new Set(["read", "grep", "find", "ls"]);
const SHELL_TOOLS = new Set(["bash", "powershell"]);

const MEMORY_SUBCOMMANDS = [
	"status",
	"tasks",
	"task",
	"back",
	"recall",
	"audit",
	"propose",
	"proposals",
	"decide",
	"link",
	"forget",
	"progress",
	"train",
	"replay",
	"activate",
	"rollback",
	"drain",
	"rebuild",
	"help",
] as const;

const MEMORY_USAGE = [
	"Usage: /memory <subcommand>",
	"  status                                    Show bridge & engine status",
	"  tasks                                     List active and frozen tasks, most recent first",
	"  task <name>                               Create or resume a task without decay",
	"  back                                      Resume the previous frozen task",
	"  Unverified fixes in evicted tasks become pending proposals for /memory decide.",
	"  recall [query]                            Run deterministic recall",
	"  audit [request_id]                        Inspect recall trace and usage",
	"  propose <source_ref> <text...>            Extract candidate proposals",
	"  proposals [pending|merge|conflict|done|all] [limit]  List staged proposals",
	"  decide <cid> [confirm|verify] [ver_ref]   Approve a staged proposal",
	"  link <src> <dst> [related|topic|fixed] [w] Link two memory IDs",
	"  forget <id> <reason...>                   Withdraw a memory or proposal",
	"  progress <id>                             Check withdrawal purge status",
	"  train                                     Train candidate ranking policy",
	"  replay <policy_version> <cases_json>      Gate candidate policy on replay cases",
	"  activate <policy_version>                 Activate a replay-passed policy",
	"  rollback                                  Roll back to baseline policy",
	"  drain [limit]                             Run maintenance outbox drain",
	"  rebuild                                   Rebuild derived summaries and FTS index",
].join("\n");

interface ReadyState {
	bridge: AgentMemoryBridge;
	dbPath: string;
	engineDir: string;
	actor: string;
	role: MemoryRole;
	identity: MemoryIdentity;
	tasks: TaskSlot[];
}

interface TaskSlot {
	runId: string;
	moduleDir?: string;
	failure?: FailureEpisode;
	modifiedFiles: Set<string>;
}

interface ToolSignal {
	tool: string;
	id: string;
	isError: boolean;
	command?: string;
	readOnly: boolean;
	signals: ReturnType<typeof extractToolSignals>;
}

interface FailureEpisode {
	toolName: string;
	failedCommand?: string;
	errors: Set<string>;
	failurePaths: Set<string>;
	editedFiles: Set<string>;
	moduleDir?: string;
}

function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

function parseBooleanFlag(value: string | undefined): boolean {
	const normalized = value?.trim().toLowerCase();
	return normalized === "1" || normalized === "true" || normalized === "yes" || normalized === "on";
}

function parseConversationScope(value: string | undefined): ConversationMemoryScope {
	return value === "workspace" || value === "private" || value === "session" ? value : "workspace";
}

function extractTextContent(content: string | ReadonlyArray<{ type: string; text?: string }>): string {
	if (typeof content === "string") return content;
	const parts: string[] = [];
	for (const part of content) {
		if (part.type === "text" && typeof part.text === "string") {
			parts.push(part.text);
		}
	}
	return parts.join("\n");
}

function latestUserPrompt(messages: readonly AgentMessage[]): string | undefined {
	for (let i = messages.length - 1; i >= 0; i--) {
		const message = messages[i];
		if (message?.role === "user") {
			return extractTextContent(message.content);
		}
	}
	return undefined;
}

function isMemoryContextMessage(message: AgentMessage): boolean {
	return message.role === "custom" && message.customType === AGENT_MEMORY_CUSTOM_TYPE;
}

function insertMemoryMessage(messages: AgentMessage[], memoryMessage: CustomMessage): AgentMessage[] {
	let insertIndex = 0;
	while (insertIndex < messages.length && messages[insertIndex]?.role === "system") {
		insertIndex++;
	}
	return [...messages.slice(0, insertIndex), memoryMessage, ...messages.slice(insertIndex)];
}

function splitCommandArgs(raw: string): string[] {
	const tokens: string[] = [];
	let current = "";
	let quote: "'" | '"' | undefined;
	let escaped = false;

	for (const ch of raw.trim()) {
		if (escaped) {
			current += ch;
			escaped = false;
			continue;
		}
		if (ch === "\\" && quote !== "'") {
			escaped = true;
			continue;
		}
		if (quote) {
			if (ch === quote) {
				quote = undefined;
			} else {
				current += ch;
			}
			continue;
		}
		if (ch === "'" || ch === '"') {
			quote = ch;
			continue;
		}
		if (/\s/.test(ch)) {
			if (current.length > 0) {
				tokens.push(current);
				current = "";
			}
			continue;
		}
		current += ch;
	}
	if (current.length > 0) {
		tokens.push(current);
	}
	return tokens;
}

function isMemoryRelation(value: string): value is MemoryRelation {
	return value === "related" || value === "topic" || value === "fixed";
}

function isStoredProposalStatus(value: string): value is StoredProposalStatus {
	return value === "pending" || value === "merge" || value === "conflict" || value === "done";
}

function collectActiveOptionalKeys(packet: RecallPacket | undefined): string[] {
	return packet ? packet.optional.map((item) => item.key) : [];
}

function createTask(runId: string, moduleDir?: string): TaskSlot {
	const namedModule = runId.startsWith("module/") ? runId.slice("module/".length) : undefined;
	return { runId, moduleDir: moduleDir ?? (namedModule || undefined), modifiedFiles: new Set() };
}

function moduleTaskId(moduleDir: string): string {
	const name = `module/${moduleDir}`;
	if (name.length <= 128) return name;
	return `module/${createHash("sha256").update(moduleDir).digest("hex")}`;
}

export function createAgentMemoryExtension(options: AgentMemoryExtensionOptions = {}): ExtensionFactory {
	const budgetTokens = options.budgetTokens ?? DEFAULT_BUDGET_TOKENS;
	const cap = options.cap ?? DEFAULT_CAP;
	const hops = options.hops ?? DEFAULT_HOPS;
	const branch = options.branch ?? DEFAULT_BRANCH;
	const visits = options.visits ?? DEFAULT_VISITS;
	const halfLife = options.halfLife ?? DEFAULT_HALF_LIFE;
	const processor = options.processor ?? "offline";
	const autoObserve = options.autoObserve ?? true;
	const autoRecordConversation =
		options.autoRecordConversation ?? parseBooleanFlag(process.env.PI_AGENT_MEMORY_RECORD_CONVERSATION);
	const conversationScope =
		options.conversationScope ?? parseConversationScope(process.env.PI_AGENT_MEMORY_CONVERSATION_SCOPE);
	const autoRecall = options.autoRecall ?? true;
	const autoPropose = options.autoPropose ?? true;
	const replaceCompaction = options.replaceCompaction ?? true;
	const registerTools = options.registerTools ?? true;
	const zeroDecayTurnLimit = options.zeroDecayTurnLimit ?? DEFAULT_ZERO_DECAY_TURN_LIMIT;
	const moduleSwitchStreak = options.moduleSwitchStreak ?? DEFAULT_MODULE_SWITCH_STREAK;
	const moduleSwitchSteps = options.moduleSwitchSteps ?? DEFAULT_MODULE_SWITCH_STEPS;
	const maxTaskSlots = options.maxTaskSlots ?? 3;
	const previousTaskBudgetRatio = Math.min(options.previousTaskBudgetRatio ?? 0.15, 0.15);
	const previousTaskMaxItems = options.previousTaskMaxItems ?? 2;
	if (!Number.isInteger(maxTaskSlots) || maxTaskSlots < 1 || maxTaskSlots > 100) {
		throw new RangeError("maxTaskSlots must be an integer from 1 to 100");
	}
	if (!Number.isInteger(previousTaskMaxItems) || previousTaskMaxItems < 0 || !(previousTaskBudgetRatio >= 0)) {
		throw new RangeError("Previous task limits must be nonnegative and the item limit must be an integer");
	}
	if (conversationScope !== "workspace" && conversationScope !== "private" && conversationScope !== "session") {
		throw new RangeError("conversationScope must be workspace, private, or session");
	}

	return (pi) => {
		let state: ReadyState | undefined;
		let unavailableReason = "Agent memory engine has not started yet.";
		let seq = 0;
		let activePromptSignals: ExtractedSignals | undefined;
		let lastRecallPacket: RecallPacket | undefined;
		let turnsSinceLastDecay = 0;
		let decayedInCurrentTurn = false;
		let regularDecayAppliedInCurrentTurn = false;
		let pendingTools: ToolSignal[] = [];
		let pendingConversation: ConversationTurn[] = [];
		let observationQueue: Promise<void> = Promise.resolve();
		const stagedProposalFingerprints = new Set<string>();

		function resetAttentionTracking(): void {
			turnsSinceLastDecay = 0;
			decayedInCurrentTurn = false;
			regularDecayAppliedInCurrentTurn = false;
			pendingTools = [];
			lastRecallPacket = undefined;
			// An empty query also suppresses the context hook's fallback to the old user prompt.
			activePromptSignals = { keys: [], refs: [], entities: [] };
		}

		function markAutoDecayApplied(): void {
			turnsSinceLastDecay = 0;
			decayedInCurrentTurn = true;
			regularDecayAppliedInCurrentTurn = true;
		}

		function markManualDecayApplied(): void {
			turnsSinceLastDecay = 0;
			decayedInCurrentTurn = true;
		}

		function enqueueObservation<T>(task: () => Promise<T>): Promise<T> {
			const next = observationQueue.then(task, task);
			observationQueue = next.then(
				() => undefined,
				() => undefined,
			);
			return next;
		}

		function trackModuleDirectory(task: TaskSlot, signal: ToolSignal): boolean {
			const dir = signal.signals.moduleDir;
			if (!dir || !task.moduleDir || dir === task.moduleDir) return false;
			pendingTools.push(signal);
			return pendingTools.length >= moduleSwitchStreak;
		}

		function nextSeq(explicitSeq?: number): number {
			if (explicitSeq !== undefined) {
				if (!Number.isInteger(explicitSeq) || explicitSeq < 1) {
					throw new AgentMemoryError("invalid", "seq must be a positive integer");
				}
				if (explicitSeq > seq) {
					seq = explicitSeq;
				}
				return explicitSeq;
			}
			const candidate = Math.max(seq + 1, Date.now());
			seq = candidate;
			return candidate;
		}

		function resolveSessionId(ctx: ExtensionContext): string {
			if (options.sessionId) return options.sessionId;
			const id = ctx.sessionManager.getSessionId();
			return id.trim().length > 0 ? id : "default";
		}

		async function closeState(): Promise<void> {
			const current = state;
			state = undefined;
			resetAttentionTracking();
			activePromptSignals = undefined;
			pendingConversation = [];
			stagedProposalFingerprints.clear();
			seq = 0;
			await current?.bridge.close();
		}

		async function listRuns(ready: ReadyState, limit = maxTaskSlots): Promise<MemoryRun[]> {
			const result = await ready.bridge.call<RunsResult>("runs", ready.identity, { limit });
			return result.runs;
		}

		// All callers, including startup, tools, compaction and commands, run in observationQueue.
		async function ensureReady(ctx: ExtensionContext): Promise<ReadyState | undefined> {
			if (state?.identity.session === resolveSessionId(ctx)) return state;
			if (state) await closeState();
			const engineDir = resolveEngineDir(ctx.cwd, options.engineDir);
			if (!engineDir) {
				unavailableReason = "Python agent memory engine (memory/bridge.py) not found.";
				return undefined;
			}
			const dbPath =
				options.dbPath ?? process.env.PI_AGENT_MEMORY_DB ?? join(getAgentDir(), "agent-memory", "memory.sqlite");
			const workspace = options.workspace ?? process.env.PI_AGENT_MEMORY_WORKSPACE ?? defaultWorkspaceName(ctx.cwd);
			const actor = options.actor ?? process.env.PI_AGENT_MEMORY_ACTOR ?? "pi";
			const role: MemoryRole = options.role ?? "writer";
			const account = options.account ?? process.env.PI_AGENT_MEMORY_ACCOUNT;
			const pythonCommand = options.pythonCommand ?? process.env.PI_AGENT_MEMORY_PYTHON ?? "python3";
			const token =
				options.token ?? process.env.PI_AGENT_MEMORY_TOKEN ?? loadOrCreateProfileToken(dbPath, workspace, actor);
			const session = resolveSessionId(ctx);
			const runId = options.runId ?? "default";

			const bridge = new AgentMemoryBridge({
				dbPath,
				engineDir,
				pythonCommand,
				cap,
				hops,
				branch,
				visits,
				halfLife,
				processor,
			});
			try {
				await bridge.grant(token, workspace, actor, role, account);
				const ready: ReadyState = {
					bridge,
					dbPath,
					engineDir,
					actor,
					role,
					identity: { token, workspace, session, runId },
					tasks: [],
				};
				const runs = await listRuns(ready);
				ready.tasks = runs.map((run) => createTask(run.run_id, run.module_dir ?? undefined));
				if (!ready.tasks.length) ready.tasks.push(createTask(runId));
				ready.identity.runId = ready.tasks[0].runId;
				seq = runs[0]?.seq ?? 0;
				if (runs.length === maxTaskSlots) {
					await bridge.call("prune_runs", ready.identity, { limit: maxTaskSlots });
				}
				state = ready;
				return ready;
			} catch (error) {
				unavailableReason = `Failed to initialize agent memory bridge: ${errorMessage(error)}`;
				await bridge.close();
				return undefined;
			}
		}

		async function switchTask(
			ready: ReadyState,
			runId: string,
			moduleDir?: string,
			ctx?: ExtensionContext,
		): Promise<void> {
			if (ready.identity.runId === runId) return;
			if (!seq) {
				// A manual switch can precede the first prompt. Persist the empty starting slot too.
				await ready.bridge.call("observe", ready.identity, {
					event_id: `task:${randomUUID()}`,
					seq: nextSeq(),
					steps: 0,
					strength: 0,
				});
			}
			const target = ready.tasks.find((slot) => slot.runId === runId) ?? createTask(runId, moduleDir);
			const identity = { ...ready.identity, runId };
			// Only commit the in-memory switch after SQLite accepted the new sequence number.
			const result = await ready.bridge.call<ObserveResult>("observe", identity, {
				event_id: `task:${randomUUID()}`,
				seq: nextSeq(),
				steps: 0,
				strength: 0,
				module_dir: target.moduleDir,
			});
			if (result.status !== "applied") throw new AgentMemoryError("stale_task");
			ready.identity = identity;
			const tasks = [target, ...ready.tasks.filter((slot) => slot !== target)];
			const evicted = tasks.slice(maxTaskSlots);
			ready.tasks = tasks.slice(0, maxTaskSlots);
			resetAttentionTracking();
			for (const slot of evicted) {
				const failure = slot.failure;
				if (!failure) continue;
				if (!failure.editedFiles.size) {
					const errors = [...failure.errors].join(", ") || "no error identifiers";
					ctx?.ui.notify(
						`Evicted task ${slot.runId} without edits. Discarded unfinished troubleshooting signals (${errors}).`,
						"warning",
					);
					continue;
				}
				try {
					const episodeId = randomUUID();
					const idempotencyKey = `pi:auto-evict:${slot.runId}:${episodeId}`;
					const draft = buildEvictedFixProposal(slot.runId, episodeId, {
						editedFiles: [...failure.editedFiles],
						errorIdentifiers: [...failure.errors],
						failurePaths: [...failure.failurePaths],
						moduleDir: failure.moduleDir ?? slot.moduleDir,
						failedCommand: failure.failedCommand,
					});
					// The engine caps source_ref at 128 characters. Keep the complete run ID in the body.
					const origin = `unverified evicted_from: ${slot.runId}`;
					const fullRef = `${idempotencyKey} ${origin}`;
					const sourceRef = fullRef.length <= 128 ? fullRef : `pi:auto-evict:${origin}`;
					if (await stageProposalDraft(ready, sourceRef, draft, idempotencyKey)) continue;
				} catch {
					// A malformed episode must not interrupt the switch or prevent pruning.
				}
				ctx?.ui.notify(`Could not stage the unverified fix for evicted task ${slot.runId}.`, "warning");
			}
			if (evicted.length) {
				await ready.bridge.call("prune_runs", identity, { limit: maxTaskSlots });
			}
		}

		async function requireReady(ctx: ExtensionContext): Promise<ReadyState> {
			const ready = await ensureReady(ctx);
			if (!ready) {
				throw new AgentMemoryError("unavailable", unavailableReason);
			}
			return ready;
		}

		async function recordExposed(ready: ReadyState, packet: RecallPacket, evidenceRef: string): Promise<void> {
			const items = [...packet.required, ...packet.optional];
			if (items.length === 0) return;
			for (const item of items) {
				try {
					await ready.bridge.call("feedback", ready.identity, {
						request_id: packet.request_id,
						stage: "exposed",
						id: item.id,
						version: item.version,
						evidence_ref: evidenceRef,
					});
				} catch {
					// Exposure logging is best-effort and must never interrupt the turn.
				}
			}
		}

		function buildRecallPayload(signals: ExtractedSignals | undefined, budget: number): Record<string, unknown> {
			const payload: Record<string, unknown> = { budget_tokens: budget };
			if (!signals) return payload;
			if (signals.keys.length > 0) payload.keys = signals.keys;
			if (signals.refs.length > 0) payload.refs = signals.refs;
			if (signals.entities.length > 0) payload.entities = signals.entities;
			if (signals.text !== undefined) payload.text = signals.text;
			return payload;
		}

		async function stageProposalDraft(
			ready: ReadyState,
			sourceRef: string,
			draft: StagedProposalDraft | undefined,
			idempotencyKey = draft?.fingerprint,
		): Promise<boolean> {
			if (!draft || !idempotencyKey || processor === "none" || ready.role !== "writer") return false;
			if (stagedProposalFingerprints.has(idempotencyKey)) return true;
			try {
				const payload: Record<string, unknown> = {
					text: draft.text,
					source_ref: sourceRef.slice(0, 128),
				};
				if (draft.contextKeys.length > 0) {
					payload.context_keys = draft.contextKeys;
				}
				const result = await ready.bridge.call<ProposeResult>("propose", ready.identity, payload);
				if (
					!result.candidates.some((candidate) => candidate.key === draft.key && candidate.status !== "rejected")
				) {
					return false;
				}
				stagedProposalFingerprints.add(idempotencyKey);
				return true;
			} catch {
				// Automatic proposal staging is best-effort and must never interrupt session execution.
				return false;
			}
		}

		const runtime: AgentMemoryToolRuntime = {
			async call<T>(ctx: ExtensionContext, op: string, payload: Record<string, unknown> = {}): Promise<T> {
				if (op === "observe") {
					const ready = await requireReady(ctx);
					const explicitSeq = typeof payload.seq === "number" ? payload.seq : undefined;
					const resolvedPayload = { ...payload, seq: nextSeq(explicitSeq) };
					const result = await ready.bridge.call<T>(op, ready.identity, resolvedPayload);
					const rawSteps = payload.steps;
					const appliedSteps = typeof rawSteps === "number" ? rawSteps : 1;
					const observeResult = result as ObserveResult;
					if (observeResult.status === "applied" && appliedSteps >= 1) {
						markManualDecayApplied();
					}
					return result;
				}
				const ready = await requireReady(ctx);
				return ready.bridge.call<T>(op, ready.identity, payload);
			},
			nextSeq,
			getDefaultBudgetTokens: () => budgetTokens,
			rememberLastRecall: (packet) => {
				lastRecallPacket = packet;
			},
			getLastRecallRequestId: () => lastRecallPacket?.request_id,
		};

		if (registerTools) {
			for (const tool of createAgentMemoryTools(runtime)) {
				// Include the tool's recall/feedback bookkeeping in the same critical section as its RPC.
				pi.registerTool({ ...tool, execute: (...args) => enqueueObservation(() => tool.execute(...args)) });
			}
		}

		pi.on("session_start", (_event, ctx) =>
			enqueueObservation(async () => {
				await closeState();
				await ensureReady(ctx);
			}),
		);

		pi.on("before_agent_start", (event, ctx) =>
			enqueueObservation(async () => {
				if (event.messageType === "custom" && event.message.customType === AGENT_MEMORY_CUSTOM_TYPE) return;
				const prompt = event.messageType === "user" ? event.prompt : extractTextContent(event.message.content);
				const ready = await ensureReady(ctx);
				if (!ready) return;
				const extracted = extractPromptSignals(prompt);
				activePromptSignals = extracted;
				if (!autoObserve) return;
				try {
					let signals = extracted;
					if (event.messageType === "user" && ready.tasks.length > 1) {
						const runs = await listRuns(ready);
						const filtered = taskPromptSignals(extracted);
						const runId = matchFrozenTask(filtered, runs);
						signals = foregroundSignals(filtered, runs, runId ?? ready.identity.runId);
						if (runId && runId !== ready.identity.runId) {
							await flushPending(ready, ctx);
							await switchTask(ready, runId, undefined, ctx);
							activePromptSignals = signals;
							return;
						}
						activePromptSignals = signals;
					}
					const res = await ready.bridge.call<ObserveResult>("observe", ready.identity, {
						event_id: `prompt:${randomUUID()}`,
						seq: nextSeq(),
						entities: signals.entities,
						refs: signals.refs,
						strength: 100,
						steps: 1,
					});
					if (res.status === "applied") markAutoDecayApplied();
				} catch {
					// Non-fatal observation error should not break user prompt execution.
				}
			}),
		);

		pi.on("message_end", (event, ctx) => {
			if (!autoRecordConversation) return;
			const message = event.message;
			if (message.role !== "user" && message.role !== "assistant") return;
			if (message.role === "assistant" && message.stopReason !== "stop" && message.stopReason !== "length") {
				return;
			}
			const text = extractTextContent(message.content).trim();
			if (!text) return;
			pendingConversation.push({
				role: message.role,
				text,
				timestamp: Number.isFinite(message.timestamp) ? message.timestamp : Date.now(),
				sessionId: resolveSessionId(ctx),
			});
		});

		pi.on("agent_settled", (event, ctx) =>
			enqueueObservation(async () => {
				const turns = pendingConversation;
				pendingConversation = [];
				if (!autoRecordConversation || event.aborted || turns.length === 0) return;
				const ready = await ensureReady(ctx);
				if (!ready) return;
				try {
					await recordConversationHistory(ready.bridge, ready.identity, turns, { scope: conversationScope });
				} catch {
					// Conversation history recording is best-effort and must not interrupt the session.
				}
			}),
		);

		pi.on("context", (event, ctx) =>
			enqueueObservation(async () => {
				const filtered = event.messages.filter((message) => !isMemoryContextMessage(message));
				const stripped = filtered.length !== event.messages.length;
				if (!autoRecall) {
					return stripped ? { messages: filtered } : undefined;
				}
				const ready = await ensureReady(ctx);
				if (!ready) {
					return stripped ? { messages: filtered } : undefined;
				}
				let signals = activePromptSignals;
				if (!signals && ready.tasks.length === 1) {
					const fallbackPrompt = latestUserPrompt(filtered);
					if (fallbackPrompt) {
						signals = extractPromptSignals(fallbackPrompt);
					}
				}
				try {
					const packet = await ready.bridge.call<RecallPacket>(
						"recall",
						ready.identity,
						buildRecallPayload(signals, budgetTokens),
					);
					lastRecallPacket = packet;
					await recordExposed(ready, packet, "pi:context");
					let previous: MemoryRun | undefined;
					const previousId = ready.tasks[1]?.runId;
					if (
						previousId &&
						previousTaskMaxItems > 0 &&
						previousTaskBudgetRatio > 0 &&
						packet.status === "ok" &&
						packet.tokens < packet.budget_tokens
					) {
						// Always revalidate expiry, versions and ACLs before rendering a frozen task.
						try {
							previous = (await listRuns(ready, 2)).find((run) => run.run_id === previousId);
						} catch {
							// Missing hints must never suppress current required constraints.
						}
					}
					const rendered = formatRecallContext(
						packet,
						previous && {
							items: previous.active,
							budgetRatio: previousTaskBudgetRatio,
							maxItems: previousTaskMaxItems,
						},
					);
					if (!rendered) {
						return stripped ? { messages: filtered } : undefined;
					}
					const memoryMessage: CustomMessage = {
						role: "custom",
						customType: AGENT_MEMORY_CUSTOM_TYPE,
						content: rendered,
						display: false,
						details: {
							request_id: packet.request_id,
							policy_version: packet.policy_version,
							status: packet.status,
							tokens: packet.tokens,
							budget_tokens: packet.budget_tokens,
						},
						timestamp: Date.now(),
					};
					return { messages: insertMemoryMessage(filtered, memoryMessage) };
				} catch {
					return stripped ? { messages: filtered } : undefined;
				}
			}),
		);

		async function applyTool(
			ready: ReadyState,
			signal: ToolSignal,
			ctx: ExtensionContext,
			mode: "normal" | "resume" | "accelerate" = "normal",
		): Promise<void> {
			const task = ready.tasks[0];
			const { tool: normalizedTool, command: rawCommand, readOnly: isReadOnlyTool } = signal;
			const { entities, refs, paths, errors, moduleDir } = signal.signals;
			if (autoObserve) {
				const bind = !task.moduleDir || mode === "accelerate" ? moduleDir : undefined;
				const regular = isReadOnlyTool || regularDecayAppliedInCurrentTurn ? 0 : 1;
				const steps =
					mode === "resume" ? 0 : mode === "accelerate" ? Math.max(regular, moduleSwitchSteps) : regular;
				if (bind || steps > 0 || entities.length > 0 || refs.length > 0) {
					try {
						const res = await ready.bridge.call<ObserveResult>("observe", ready.identity, {
							event_id: `tool:${signal.id}:${randomUUID()}`,
							seq: nextSeq(),
							entities,
							refs,
							strength: signal.isError ? 100 : 80,
							steps,
							module_dir: bind,
						});
						if (res.status === "applied") {
							if (bind) task.moduleDir = bind;
							if (steps >= 1) markAutoDecayApplied();
						}
					} catch {
						// Observation errors are non-fatal.
					}
				}
			}

			if (!autoPropose) return;

			if (signal.isError) {
				const actionableFailure =
					errors.length > 0 || (!isReadOnlyTool && (rawCommand !== undefined || paths.length > 0));
				if (!actionableFailure) return;
				const inferredModule =
					moduleDir ?? paths.map((p) => extractModuleDir(p, ctx.cwd)).find((dir) => dir !== undefined);
				if (!task.failure) {
					task.failure = {
						toolName: normalizedTool,
						failedCommand: !isReadOnlyTool ? rawCommand : undefined,
						errors: new Set(errors),
						failurePaths: new Set(paths),
						editedFiles: new Set(),
						moduleDir: inferredModule,
					};
				} else {
					if (!isReadOnlyTool && rawCommand) {
						task.failure.failedCommand = rawCommand;
					}
					for (const err of errors) task.failure.errors.add(err);
					for (const p of paths) task.failure.failurePaths.add(p);
					if (!task.failure.moduleDir && inferredModule) {
						task.failure.moduleDir = inferredModule;
					}
				}
				return;
			}

			if (normalizedTool === "edit" || normalizedTool === "write") {
				for (const p of paths) {
					task.modifiedFiles.add(p);
					if (task.failure) {
						task.failure.editedFiles.add(p);
						if (!task.failure.moduleDir) {
							task.failure.moduleDir = moduleDir ?? extractModuleDir(p, ctx.cwd);
						}
					}
				}
				return;
			}

			if (!isReadOnlyTool && rawCommand && task.failure) {
				const normalizedCmd = rawCommand.replace(/\s+/g, " ");
				const normalizedFailed = task.failure.failedCommand?.replace(/\s+/g, " ");
				const matchesVerification =
					isVerificationCommand(rawCommand) ||
					(normalizedFailed !== undefined && normalizedCmd === normalizedFailed);
				if (!matchesVerification) return;

				const resolvedEpisode = task.failure;
				task.failure = undefined;
				if (resolvedEpisode.editedFiles.size === 0) return;

				const draft = buildFixVerifiedProposal({
					editedFiles: [...resolvedEpisode.editedFiles],
					errorIdentifiers: [...resolvedEpisode.errors],
					failurePaths: [...resolvedEpisode.failurePaths],
					moduleDir: resolvedEpisode.moduleDir,
					failedCommand: resolvedEpisode.failedCommand,
					verificationCommand: rawCommand,
					activeKeys: collectActiveOptionalKeys(lastRecallPacket),
					cwd: ctx.cwd,
				});
				await stageProposalDraft(ready, `pi:auto-fix:${signal.id}`, draft);
			}
		}

		async function flushPending(ready: ReadyState, ctx: ExtensionContext): Promise<void> {
			const pending = pendingTools;
			pendingTools = [];
			if (maxTaskSlots === 1) return; // Already observed in single-run mode.
			for (const signal of pending) await applyTool(ready, signal, ctx);
		}

		pi.on("tool_result", async (event, ctx) => {
			if ((!autoObserve && !autoPropose) || event.toolName.startsWith("memory_")) return;
			const tool = event.toolName.toLowerCase();
			const command =
				SHELL_TOOLS.has(tool) && typeof event.input.command === "string" ? event.input.command.trim() : undefined;
			const signal: ToolSignal = {
				tool,
				command,
				id: event.toolCallId,
				isError: event.isError,
				readOnly:
					READ_ONLY_EXPLORATION_TOOLS.has(tool) || (command !== undefined && isReadOnlyShellCommand(command)),
				signals: extractToolSignals(
					event.toolName,
					event.input,
					extractTextContent(event.content),
					event.isError,
					ctx.cwd,
				),
			};
			await enqueueObservation(async () => {
				const ready = await ensureReady(ctx);
				if (!ready) return;
				const dir = signal.signals.moduleDir;
				if (
					pendingTools.length &&
					((dir && pendingTools[0].signals.moduleDir !== dir) ||
						(command &&
							!signal.readOnly &&
							pendingTools.some((item) => item.isError || item.tool === "edit" || item.tool === "write")))
				) {
					await flushPending(ready, ctx);
				}
				if (!autoObserve || !dir) return applyTool(ready, signal, ctx);
				const switchedModule = trackModuleDirectory(ready.tasks[0], signal);
				if (maxTaskSlots === 1) {
					if (switchedModule) pendingTools = [];
					return applyTool(ready, signal, ctx, switchedModule ? "accelerate" : "normal");
				}
				// Hold the first file signal until the streak resolves, so it cannot activate
				// the new module in the old run. A one-off peek is flushed back to its owner.
				if (!switchedModule) {
					if (!pendingTools.length) await applyTool(ready, signal, ctx);
					return;
				}
				const batch = pendingTools;
				const target = ready.tasks.find((slot) => slot.moduleDir === dir)?.runId ?? moduleTaskId(dir);
				try {
					await switchTask(ready, target, dir, ctx);
				} catch {
					// A failed switch must not replay the batch into a different task.
					pendingTools = [];
					return;
				}
				pendingTools = [];
				for (const item of batch) await applyTool(ready, item, ctx, "resume");
			});
		});

		pi.on("turn_end", async (event, ctx) => {
			if (!autoObserve) return;
			await enqueueObservation(async () => {
				const hadDecay = decayedInCurrentTurn;
				decayedInCurrentTurn = false;
				regularDecayAppliedInCurrentTurn = false;
				if (hadDecay) {
					turnsSinceLastDecay = 0;
					return;
				}
				turnsSinceLastDecay += 1;
				if (turnsSinceLastDecay < zeroDecayTurnLimit) return;
				const ready = await ensureReady(ctx);
				if (!ready) return;
				try {
					const res = await ready.bridge.call<ObserveResult>("observe", ready.identity, {
						event_id: `turn_decay:${event.turnIndex}:${randomUUID()}`,
						seq: nextSeq(),
						entities: [],
						refs: [],
						strength: 0,
						steps: 1,
					});
					if (res.status === "applied") {
						turnsSinceLastDecay = 0;
					}
				} catch {
					// Autonomous decay tick errors are non-fatal.
				}
			});
		});

		pi.on("session_before_compact", (event, ctx) =>
			enqueueObservation(async () => {
				if (!replaceCompaction && !autoPropose) return;
				const ready = await ensureReady(ctx);
				if (!ready) return;
				await flushPending(ready, ctx);
				const task = ready.tasks[0];
				let packet = lastRecallPacket;
				if (replaceCompaction) {
					packet = await ready.bridge.call<RecallPacket>(
						"recall",
						ready.identity,
						buildRecallPayload(activePromptSignals, Math.max(budgetTokens, 2048)),
					);
					lastRecallPacket = packet;
				}
				if (autoPropose) {
					// Pi's fileOps cover the whole session. On resume only attribute a historical
					// edit to this task if it owns the module unambiguously.
					const files = new Set(task.modifiedFiles);
					const module = task.moduleDir;
					const ownsModule = module && !ready.tasks.slice(1).some((other) => other.moduleDir === module);
					const { written, edited } = event.preparation.fileOps;
					for (const path of [...written, ...edited]) {
						if (ready.tasks.length === 1 || (ownsModule && extractModuleDir(path, ctx.cwd) === module)) {
							files.add(path);
						}
					}
					const draft = buildCompactionCheckpointProposal({
						modifiedFiles: [...files],
						unresolvedErrors: task.failure ? [...task.failure.errors] : [],
						failurePaths: task.failure ? [...task.failure.failurePaths] : [],
						moduleDir: task.failure?.moduleDir ?? task.moduleDir,
						activeKeys: collectActiveOptionalKeys(packet),
						workspace: ready.identity.workspace,
						cwd: ctx.cwd,
					});
					await stageProposalDraft(ready, `pi:auto-compact:${event.preparation.firstKeptEntryId}`, draft);
				}
				if (!replaceCompaction || !packet) return;
				await recordExposed(ready, packet, "pi:compaction");
				return {
					compaction: buildMemoryCompaction(event.preparation, packet, ready.identity.workspace, ready.actor),
				};
			}),
		);

		pi.on("session_shutdown", (_event, ctx) =>
			enqueueObservation(async () => {
				try {
					if (state) await flushPending(state, ctx);
				} finally {
					await closeState();
				}
			}),
		);

		async function handleCommand(args: string, ctx: ExtensionCommandContext): Promise<void> {
			const tokens = splitCommandArgs(args);
			const subcommand = tokens[0] ?? "status";

			if (subcommand === "help") {
				ctx.ui.notify(MEMORY_USAGE, "info");
				return;
			}

			let ready: ReadyState;
			try {
				ready = await requireReady(ctx);
			} catch (error) {
				ctx.ui.notify(errorMessage(error), "error");
				return;
			}

			try {
				switch (subcommand) {
					case "tasks": {
						const runs = await listRuns(ready);
						const tasks = ready.tasks.map((task, i) => {
							const run = runs.find((r) => r.run_id === task.runId);
							const active = run?.active ?? [];
							return {
								run_id: task.runId,
								state: i === 0 ? "foreground" : "frozen",
								module_dir: task.moduleDir,
								seq: run?.seq ?? 0,
								active_count: active.length,
								keys: active.slice(0, 5).map((item) => item.key),
							};
						});
						ctx.ui.notify(JSON.stringify({ tasks }, null, 2), "info");
						return;
					}
					case "task":
					case "back": {
						const target = subcommand === "back" ? ready.tasks[1]?.runId : tokens.slice(1).join(" ").trim();
						if (!target || [...target].length > 128 || /[\r\n]/.test(target)) {
							ctx.ui.notify(
								subcommand === "back" ? "No previous task." : "Usage: /memory task <name> (1–128 characters)",
								"warning",
							);
							return;
						}
						await flushPending(ready, ctx);
						await switchTask(ready, target, undefined, ctx);
						ctx.ui.notify(`Foreground task: ${ready.identity.runId}`, "info");
						return;
					}
					case "status": {
						const info = await ready.bridge.ping();
						const lines = [
							`Agent Memory Status`,
							`  db: ${ready.dbPath}`,
							`  engine: ${ready.engineDir}`,
							`  workspace: ${ready.identity.workspace} | actor: ${ready.actor} (${ready.role})`,
							`  session: ${ready.identity.session} | run: ${ready.identity.runId}`,
							`  tasks: ${ready.tasks.length}/${maxTaskSlots} | frozen: ${
								ready.tasks
									.slice(1)
									.map((t) => t.runId)
									.join(", ") || "(none)"
							}`,
							`  previous task: ${previousTaskMaxItems} summaries, up to ${previousTaskBudgetRatio * 100}% of optional budget`,
							`  conversation capture: ${autoRecordConversation ? `on (${conversationScope})` : "off"}`,
							`  fts5: ${String(info.fts)} | cap: ${info.cap} | hops: ${info.hops} | branch: ${info.branch} | visits: ${info.visits} | half_life: ${info.half_life} | processor: ${info.processor}`,
							`  last_request_id: ${lastRecallPacket?.request_id ?? "(none)"}`,
						];
						ctx.ui.notify(lines.join("\n"), "info");
						return;
					}
					case "recall": {
						const query = tokens.slice(1).join(" ").trim();
						const signals = query.length > 0 ? extractPromptSignals(query) : undefined;
						const packet = await ready.bridge.call<RecallPacket>(
							"recall",
							ready.identity,
							buildRecallPayload(signals, budgetTokens),
						);
						lastRecallPacket = packet;
						const rendered = formatRecallContext(packet) ?? "No matching or active memories.";
						ctx.ui.notify(rendered, "info");
						return;
					}
					case "audit": {
						const requestId = tokens[1] ?? lastRecallPacket?.request_id;
						if (!requestId) {
							ctx.ui.notify("Usage: /memory audit <request_id>", "warning");
							return;
						}
						const result = await ready.bridge.call<AuditResult>("audit", ready.identity, {
							request_id: requestId,
						});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "propose": {
						const sourceRef = tokens[1];
						const text = tokens.slice(2).join(" ").trim();
						if (!sourceRef || !text) {
							ctx.ui.notify("Usage: /memory propose <source_ref> <text...>", "warning");
							return;
						}
						const result = await ready.bridge.call<ProposeResult>("propose", ready.identity, {
							source_ref: sourceRef,
							text,
						});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "proposals": {
						const stateArg = tokens[1]?.toLowerCase();
						let states: StoredProposalStatus[] = ["pending", "merge", "conflict"];
						let limitToken = tokens[2];
						if (stateArg !== undefined) {
							if (stateArg === "all") {
								states = ["pending", "merge", "conflict", "done"];
							} else if (isStoredProposalStatus(stateArg)) {
								states = [stateArg];
							} else if (/^\d+$/.test(stateArg) && tokens[2] === undefined) {
								limitToken = stateArg;
							} else {
								ctx.ui.notify("Usage: /memory proposals [pending|merge|conflict|done|all] [limit]", "warning");
								return;
							}
						}
						const limit = limitToken !== undefined ? Number(limitToken) : 50;
						if (!Number.isInteger(limit) || limit < 1 || limit > 200) {
							ctx.ui.notify("Limit must be an integer between 1 and 200.", "warning");
							return;
						}
						const result = await ready.bridge.call<ProposalsListResult>("proposals", ready.identity, {
							states,
							limit,
						});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "decide": {
						const cid = tokens[1];
						if (!cid) {
							ctx.ui.notify("Usage: /memory decide <cid> [confirm|verify] [verification_ref]", "warning");
							return;
						}
						const action = tokens[2] ?? "confirm";
						if (action !== "confirm" && action !== "verify") {
							ctx.ui.notify("Action must be 'confirm' or 'verify'.", "warning");
							return;
						}
						const payload: Record<string, unknown> = { cid, action };
						if (tokens[3]) payload.verification_ref = tokens[3];
						const result = await ready.bridge.call<DecideResult>("decide", ready.identity, payload);
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "link": {
						const src = tokens[1];
						const dst = tokens[2];
						if (!src || !dst) {
							ctx.ui.notify("Usage: /memory link <src> <dst> [related|topic|fixed] [weight]", "warning");
							return;
						}
						const relationArg = tokens[3] ?? "related";
						if (!isMemoryRelation(relationArg)) {
							ctx.ui.notify("Relation must be 'related', 'topic', or 'fixed'.", "warning");
							return;
						}
						const weight = tokens[4] !== undefined ? Number(tokens[4]) : 0.9;
						const result = await ready.bridge.call<LinkResult>("link", ready.identity, {
							src,
							dst,
							relation: relationArg,
							weight,
						});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "forget": {
						const id = tokens[1];
						const reason = tokens.slice(2).join(" ").trim();
						if (!id || !reason) {
							ctx.ui.notify("Usage: /memory forget <id> <reason...>", "warning");
							return;
						}
						const result = await ready.bridge.call<ForgetResult>("forget", ready.identity, {
							id,
							reason,
							idempotency_key: randomUUID(),
							scope: "all_versions",
						});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "progress": {
						const id = tokens[1];
						if (!id) {
							ctx.ui.notify("Usage: /memory progress <id>", "warning");
							return;
						}
						const result = await ready.bridge.call<ProgressResult>("progress", ready.identity, { id });
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "train": {
						const result = await ready.bridge.call<TrainResult>("train", ready.identity, {});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "replay": {
						const policyVersion = tokens[1];
						const rawCases = tokens.slice(2).join(" ").trim();
						if (!policyVersion || !rawCases) {
							ctx.ui.notify("Usage: /memory replay <policy_version> <cases_json>", "warning");
							return;
						}
						const cases = JSON.parse(rawCases) as ReplayCase[];
						const result = await ready.bridge.call<ReplayReport>("replay", ready.identity, {
							policy_version: policyVersion,
							cases,
						});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "activate": {
						const policyVersion = tokens[1];
						if (!policyVersion) {
							ctx.ui.notify("Usage: /memory activate <policy_version>", "warning");
							return;
						}
						const result = await ready.bridge.call<PolicyActivationResult>("activate", ready.identity, {
							policy_version: policyVersion,
						});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "rollback": {
						const result = await ready.bridge.call<PolicyActivationResult>("rollback", ready.identity, {});
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "drain": {
						const limit = tokens[1] !== undefined ? Number(tokens[1]) : 1000;
						const result = await ready.bridge.drain(limit);
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					case "rebuild": {
						const result = await ready.bridge.rebuild();
						ctx.ui.notify(JSON.stringify(result, null, 2), "info");
						return;
					}
					default:
						ctx.ui.notify(`Unknown /memory subcommand: ${subcommand}\n\n${MEMORY_USAGE}`, "warning");
				}
			} catch (error) {
				ctx.ui.notify(`Agent memory command failed: ${errorMessage(error)}`, "error");
			}
		}

		pi.registerCommand("memory", {
			description: "Inspect and govern the deterministic SQLite agent memory system",
			getArgumentCompletions: (prefix) => {
				const trimmed = prefix.trimStart();
				if (trimmed.includes(" ")) return null;
				const matches = MEMORY_SUBCOMMANDS.filter((item) => item.startsWith(trimmed)).map((item) => ({
					value: `${item} `,
					label: item,
				}));
				return matches.length > 0 ? matches : null;
			},
			handler: (args, ctx) => enqueueObservation(() => handleCommand(args, ctx)),
		});
	};
}

export default createAgentMemoryExtension();
