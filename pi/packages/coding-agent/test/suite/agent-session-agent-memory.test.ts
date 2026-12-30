import { existsSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, fauxToolCall, type TranscriptContext } from "@earendil-works/pi-ai";
import type { ToolResultMessage } from "@earendil-works/pi-ai/compat";
import { Type } from "typebox";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
	AGENT_MEMORY_CUSTOM_TYPE,
	AgentMemoryBridge,
	type AgentMemoryExtensionOptions,
	type AuditResult,
	buildCompactionCheckpointProposal,
	buildConversationMemoryRecords,
	buildFixVerifiedProposal,
	createAgentMemoryExtension,
	type DecideResult,
	extractErrorIdentifiers,
	extractModuleDir,
	extractToolSignals,
	formatRecallContext,
	isReadOnlyShellCommand,
	isVerificationCommand,
	normalizeToolPath,
	type PolicyActivationResult,
	type ProgressResult,
	type ProposalsListResult,
	type ProposeResult,
	type RecallPacket,
	type RememberResult,
	type ReplayReport,
	recordConversationHistory,
	type TrainResult,
} from "../../src/extensions/agent-memory/index.ts";
import { buildEvictedFixProposal } from "../../src/extensions/agent-memory/signals.ts";
import {
	createHarness,
	createTestUiContext,
	getMessageText,
	getToolResult,
	type Harness,
	type HarnessOptions,
} from "./harness.ts";

const HERE = dirname(fileURLToPath(import.meta.url));
const ENGINE_DIR = resolve(HERE, "../../../../..");

interface ManagedSession {
	harness: Harness;
	notifications: Array<{ message: string; level: string }>;
}

function extractRequestText(context: TranscriptContext): string {
	return context.messages.map((message) => getMessageText(message)).join("\n---\n");
}

describe("AgentSession built-in agent-memory integration", () => {
	const sessions: ManagedSession[] = [];
	const tempDirs: string[] = [];

	function makeTempDb(): { dir: string; dbPath: string } {
		const dir = join(tmpdir(), `pi-agent-memory-test-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`);
		mkdirSync(dir, { recursive: true });
		tempDirs.push(dir);
		return { dir, dbPath: join(dir, "memory.sqlite") };
	}

	async function createMemorySession(
		memoryOptions: AgentMemoryExtensionOptions,
		harnessOptions: Omit<HarnessOptions, "extensionFactories"> = {},
	): Promise<ManagedSession> {
		const notifications: Array<{ message: string; level: string }> = [];
		const harness = await createHarness({
			...harnessOptions,
			extensionFactories: [
				createAgentMemoryExtension({
					engineDir: ENGINE_DIR,
					...memoryOptions,
				}),
			],
		});
		await harness.session.bindExtensions({
			uiContext: createTestUiContext({
				notify: (message, level) => {
					notifications.push({ message, level: level ?? "info" });
				},
			}),
		});
		const managed: ManagedSession = { harness, notifications };
		sessions.push(managed);
		return managed;
	}

	async function shutdownSession(managed: ManagedSession): Promise<void> {
		await managed.harness.session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
	}

	async function runMemoryCommand(managed: ManagedSession, args: string): Promise<string> {
		const before = managed.notifications.length;
		await managed.harness.session.prompt(`/memory ${args}`);
		const added = managed.notifications.slice(before);
		return added.map((entry) => entry.message).join("\n");
	}

	async function taskList(managed: ManagedSession) {
		const result = JSON.parse(await runMemoryCommand(managed, "tasks")) as {
			tasks: Array<{ run_id: string; state: string; seq: number; active_count: number; keys: string[] }>;
		};
		return result.tasks;
	}

	async function captureMemory(managed: ManagedSession, prompt: string): Promise<string> {
		let content = "";
		managed.harness.setResponses([
			(context) => {
				content =
					context.messages
						.map(getMessageText)
						.find((text) => text.startsWith("<agent-memory ") || text.startsWith("[Previous Task Summary]")) ??
					"";
				return fauxAssistantMessage("OK");
			},
		]);
		await managed.harness.session.prompt(prompt);
		return content;
	}

	async function focus(managed: ManagedSession, key: string, entities: string[], strength = 100): Promise<string> {
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key,
						value: `Details for ${key} with a much longer body and private trailing information`,
						source_ref: "test:focus",
						entities,
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[
					fauxToolCall("memory_observe", {
						entities: [entities[0]],
						strength,
						steps: 0,
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("OK"),
		]);
		await managed.harness.session.prompt("继续");
		return (JSON.parse(getMessageText(getToolResult(managed.harness, "memory_remember"))) as RememberResult).id;
	}

	afterEach(async () => {
		while (sessions.length > 0) {
			const managed = sessions.pop();
			if (!managed) continue;
			try {
				await shutdownSession(managed);
			} catch {
				// Ignore teardown errors if session was already shut down in the test body.
			}
			managed.harness.cleanup();
		}
		while (tempDirs.length > 0) {
			const dir = tempDirs.pop();
			if (dir && existsSync(dir)) {
				rmSync(dir, { recursive: true, force: true });
			}
		}
	});

	it("recalls required workspace rules across cold sessions, records exposed audit, and enforces private isolation", async () => {
		const { dbPath } = makeTempDb();

		const session1 = await createMemorySession({
			dbPath,
			workspace: "W1",
			actor: "alice",
			token: "token-alice",
		});
		session1.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "policy.no_auto_topup",
						value: false,
						source_ref: "user:rule-1",
						scope: "workspace",
						kind: "rule",
						required: true,
						idempotency_key: "req-rule-1",
					}),
					fauxToolCall("memory_remember", {
						key: "alice.secret_note",
						value: "only alice can see this",
						source_ref: "user:private-1",
						idempotency_key: "priv-note-1",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Saved both entries."),
		]);
		await session1.harness.session.prompt("Store our top-up rule and my private note.");

		const rememberResults = session1.harness.session.messages.filter(
			(message) => message.role === "toolResult" && message.toolName === "memory_remember",
		);
		expect(rememberResults).toHaveLength(2);
		const ruleRecord = JSON.parse(getMessageText(rememberResults[0])) as RememberResult;
		const privateRecord = JSON.parse(getMessageText(rememberResults[1])) as RememberResult;
		expect(ruleRecord.version).toBe(1);
		expect(privateRecord.version).toBe(1);
		await shutdownSession(session1);

		// Cold-start session 2 for the same actor should inject the required rule automatically.
		const session2 = await createMemorySession({
			dbPath,
			workspace: "W1",
			actor: "alice",
			token: "token-alice",
		});
		const capturedRequests: string[] = [];
		session2.harness.setResponses([
			(context) => {
				capturedRequests.push(extractRequestText(context));
				return fauxAssistantMessage("Acknowledged.");
			},
		]);
		await session2.harness.session.prompt("Start working on the next unrelated task.");

		expect(capturedRequests).toHaveLength(1);
		expect(capturedRequests[0]).toContain("<agent-memory ");
		expect(capturedRequests[0]).toContain("policy.no_auto_topup");
		expect(capturedRequests[0]).toContain("[required]");

		const auditOutput = await runMemoryCommand(session2, "audit");
		const audit = JSON.parse(auditOutput) as AuditResult;
		expect(audit.usage).toEqual(
			expect.arrayContaining([
				expect.objectContaining({
					id: ruleRecord.id,
					version: 1,
					stage: "exposed",
					evidence_ref: "pi:context",
				}),
			]),
		);
		await shutdownSession(session2);

		// Different actor in the same workspace sees workspace rule, but cannot read Alice's private record.
		const session3 = await createMemorySession({
			dbPath,
			workspace: "W1",
			actor: "bob",
			token: "token-bob",
		});
		const bobRequests: string[] = [];
		session3.harness.setResponses([
			(context) => {
				bobRequests.push(extractRequestText(context));
				return fauxAssistantMessage([fauxToolCall("memory_read", { id: privateRecord.id })], {
					stopReason: "toolUse",
				});
			},
			fauxAssistantMessage("Private entry was blocked."),
		]);
		await session3.harness.session.prompt("Check shared rules and try reading alice's note.");

		expect(bobRequests[0]).toContain("policy.no_auto_topup");
		expect(bobRequests[0]).not.toContain("only alice can see this");
		const bobRead = getToolResult(session3.harness, "memory_read");
		expect(bobRead.isError).toBe(true);
		expect(getMessageText(bobRead)).toContain("not_found");
	});

	it("automatically records completed user and assistant turns for later cross-session recall", async () => {
		const { dbPath } = makeTempDb();

		const first = await createMemorySession({
			dbPath,
			workspace: "W-conversation",
			actor: "alice",
			token: "token-conversation",
			autoRecordConversation: true,
		});
		first.harness.setResponses([fauxAssistantMessage("The maintenance token for the observatory is cobalt-7421.")]);
		await first.harness.session.prompt(
			"The greenhouse access phrase is verbena-88. Please confirm the maintenance status.",
		);
		await shutdownSession(first);

		const second = await createMemorySession({
			dbPath,
			workspace: "W-conversation",
			actor: "alice",
			token: "token-conversation",
		});
		const recalled = await captureMemory(
			second,
			"What are the greenhouse access phrase and observatory maintenance token?",
		);

		expect(recalled).toContain("verbena-88");
		expect(recalled).toContain("cobalt-7421");
	});

	it("imports arbitrary conversation history in bounded chunks and recalls it later", async () => {
		const { dbPath } = makeTempDb();
		const filler = "Routine greenhouse inspection note. ".repeat(220);
		const fact = "The observatory maintenance token is cobalt-7421.";
		const text = filler + fact;
		const turn = {
			role: "assistant" as const,
			text,
			timestamp: 1_700_000_000_000,
			sessionId: "session-7",
			sourceRef: "longmemeval:q1:session-7:turn-3",
		};
		const records = buildConversationMemoryRecords(turn);
		expect(records.length).toBeGreaterThan(1);
		expect(records.map((record) => record.value.text).join("")).toBe(text);
		for (const record of records) {
			expect(Buffer.byteLength(JSON.stringify(record.value), "utf8")).toBeLessThanOrEqual(8192);
			expect(record.sourceRef.startsWith("longmemeval:q1:session-7:turn-3:p")).toBe(true);
		}

		const bridge = new AgentMemoryBridge({
			dbPath,
			engineDir: ENGINE_DIR,
			pythonCommand: "python3",
			cap: 4096,
			hops: 2,
			branch: 10,
			visits: 100,
			halfLife: 4,
			processor: "offline",
		});
		try {
			await bridge.grant("token-history", "W-history", "historian", "writer");
			const recorded = await recordConversationHistory(
				bridge,
				{ token: "token-history", workspace: "W-history", session: "import", runId: "default" },
				[turn],
			);
			expect(recorded).toBe(records.length);
		} finally {
			await bridge.close();
		}

		const managed = await createMemorySession({
			dbPath,
			workspace: "W-history",
			actor: "historian",
			token: "token-history",
		});
		const recalled = await captureMemory(managed, "What is the observatory maintenance token?");
		expect(recalled).toContain("cobalt-7421");
	});

	it("links adjacent conversation turns in a session and prioritizes rare multi-term/stemmed matches over filler", async () => {
		const { dbPath } = makeTempDb();
		const fillerTurns = Array.from({ length: 18 }, (_, index) => ({
			role: "user" as const,
			text: `Session filler ${index}: discussing general daily classes and practice schedules.`,
			timestamp: 1_700_000_010_000 + index * 1000,
			sessionId: `filler-${index}`,
			sourceRef: `chat:filler-${index}:t1`,
		}));
		const targetTurns = [
			{
				role: "assistant" as const,
				text: "Do you prefer studio yoga classes or practicing on your own?",
				timestamp: 1_700_000_500_000,
				date: "2023/05/20 (Sat) 19:19",
				sessionId: "target-session",
				sourceRef: "chat:target:t1",
			},
			{
				role: "user" as const,
				text: "I use LotusFlow at home every morning and marinated ribs afterward.",
				timestamp: 1_700_000_501_000,
				date: "2023/05/20 (Sat) 19:20",
				sessionId: "target-session",
				sourceRef: "chat:target:t2",
			},
		];

		const bridge = new AgentMemoryBridge({
			dbPath,
			engineDir: ENGINE_DIR,
			pythonCommand: "python3",
			cap: 4096,
			hops: 2,
			branch: 10,
			visits: 100,
			halfLife: 4,
			processor: "none",
		});
		try {
			await bridge.grant("token-adj", "W-adj", "historian", "writer");
			await recordConversationHistory(
				bridge,
				{ token: "token-adj", workspace: "W-adj", session: "import", runId: "default" },
				[...fillerTurns, ...targetTurns],
			);
		} finally {
			await bridge.close();
		}

		const managed = await createMemorySession({
			dbPath,
			workspace: "W-adj",
			actor: "historian",
			token: "token-adj",
			budgetTokens: 1024,
		});
		const yogaRecall = await captureMemory(managed, "Where do I take yoga classes?");
		expect(yogaRecall).toContain("LotusFlow");
		expect(yogaRecall).toContain("2023/05/20 (Sat) 19:20");

		const stemRecall = await captureMemory(managed, "How did I marinate the ribs?");
		expect(stemRecall).toContain("marinated ribs");
	});

	it("enforces optimistic concurrency on memory_revise and supports withdrawal purge via memory_forget/progress", async () => {
		const { dbPath } = makeTempDb();
		const managed = await createMemorySession({
			dbPath,
			workspace: "W2",
			actor: "pi",
			token: "token-w2",
		});

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "build.command",
						value: "npm test",
						source_ref: "doc:v1",
						scope: "workspace",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Created v1."),
		]);
		await managed.harness.session.prompt("Remember build command.");
		const created = JSON.parse(getMessageText(getToolResult(managed.harness, "memory_remember"))) as RememberResult;

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_revise", {
						id: created.id,
						expected_version: 1,
						value: "npm run check",
						source_ref: "doc:v2",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[
					fauxToolCall("memory_revise", {
						id: created.id,
						expected_version: 1,
						value: "stale overwrite",
						source_ref: "doc:stale",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[
					fauxToolCall("memory_forget", {
						id: created.id,
						reason: "obsolete command",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Done with revise and forget."),
		]);
		await managed.harness.session.prompt("Update build command twice and then forget it.");

		const reviseResults = managed.harness.session.messages.filter(
			(message): message is ToolResultMessage =>
				message.role === "toolResult" && message.toolName === "memory_revise",
		);
		expect(reviseResults).toHaveLength(2);
		expect(reviseResults[0]?.isError).toBe(false);
		expect((JSON.parse(getMessageText(reviseResults[0])) as RememberResult).version).toBe(2);
		expect(reviseResults[1]?.isError).toBe(true);
		expect(getMessageText(reviseResults[1])).toContain("conflict");

		// Drain outbox explicitly via /memory drain and verify purge completion.
		await runMemoryCommand(managed, "drain");
		const progressOutput = await runMemoryCommand(managed, `progress ${created.id}`);
		const progress = JSON.parse(progressOutput) as ProgressResult;
		expect(progress.status).toBe("purged");

		managed.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("memory_read", { id: created.id })], { stopReason: "toolUse" }),
			fauxAssistantMessage("Confirmed purged."),
		]);
		await managed.harness.session.prompt("Try reading withdrawn record.");
		const readAfterForget = getToolResult(managed.harness, "memory_read");
		expect(readAfterForget.isError).toBe(true);
		expect(getMessageText(readAfterForget)).toContain("not_found");
	});

	it("propagates 2-hop graph focus on tool_result and evicts stale working-set items while keeping long-term memory", async () => {
		const { dbPath } = makeTempDb();
		const inspectFileTool: AgentTool = {
			name: "inspect_file",
			label: "inspect_file",
			description: "Inspect a project source file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `Inspected ${(params as { path: string }).path} cleanly.` }],
				details: {},
			}),
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W3",
				actor: "pi",
				token: "token-w3",
				halfLife: 4,
				hops: 2,
			},
			{ tools: [inspectFileTool] },
		);

		// Seed 3 nodes A -> B -> C with entity only on A ("downloader.py").
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "node.a",
						value: "Primary downloader entry",
						source_ref: "seed:a",
						scope: "workspace",
						entities: ["downloader.py"],
					}),
					fauxToolCall("memory_remember", {
						key: "node.b",
						value: "Retry middleware for downloader",
						source_ref: "seed:b",
						scope: "workspace",
					}),
					fauxToolCall("memory_remember", {
						key: "node.c",
						value: "Backup CDN mirror config",
						source_ref: "seed:c",
						scope: "workspace",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Seeded nodes."),
		]);
		await managed.harness.session.prompt("Seed graph nodes.");
		const seeded = managed.harness.session.messages
			.filter((message) => message.role === "toolResult" && message.toolName === "memory_remember")
			.map((message) => JSON.parse(getMessageText(message)) as RememberResult);
		expect(seeded).toHaveLength(3);
		const [nodeA, nodeB, nodeC] = seeded;
		if (!nodeA || !nodeB || !nodeC) throw new Error("expected 3 seeded nodes");

		await runMemoryCommand(managed, `link ${nodeA.id} ${nodeB.id} related 0.9`);
		await runMemoryCommand(managed, `link ${nodeB.id} ${nodeC.id} related 0.9`);

		// Trigger a non-memory tool whose path mentions downloader.py -> tool_result observes -> 2-hop focus activates A, B, C.
		const postToolRequests: string[] = [];
		managed.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("inspect_file", { path: "src/downloader.py" })], {
				stopReason: "toolUse",
			}),
			(context) => {
				postToolRequests.push(extractRequestText(context));
				return fauxAssistantMessage("Focused graph context received.");
			},
		]);
		await managed.harness.session.prompt("Inspect the source file.");

		expect(postToolRequests).toHaveLength(1);
		expect(postToolRequests[0]).toContain("node.a");
		expect(postToolRequests[0]).toContain("node.b");
		expect(postToolRequests[0]).toContain("node.c");
		expect(postToolRequests[0]).toContain("rel=related->related");

		// Advance 12 half-life steps via observe so scores decay below eviction threshold (< 20).
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_observe", {
						entities: ["unrelated_task_xyz"],
						steps: 12,
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Advanced decay."),
		]);
		await managed.harness.session.prompt("Move to another unrelated topic.");

		const afterDecayRequests: string[] = [];
		managed.harness.setResponses([
			(context) => {
				afterDecayRequests.push(extractRequestText(context));
				return fauxAssistantMessage([fauxToolCall("memory_recall", { keys: ["node.c"] })], {
					stopReason: "toolUse",
				});
			},
			fauxAssistantMessage("Long-term node.c still intact."),
		]);
		await managed.harness.session.prompt("Check what is currently in working memory.");

		// Evicted from automatic working-set injection:
		expect(afterDecayRequests[0]).not.toContain("node.c");
		// Still stored and retrievable by exact key in long-term SQLite authority:
		const packet = getToolResult(managed.harness, "memory_recall").details as unknown as RecallPacket;
		expect(packet.optional.map((item) => item.key)).toContain("node.c");
		expect(packet.optional[0]?.value).toBe("Backup CDN mirror config");
	});

	it("replaces Pi compaction deterministically without any LLM summary calls", async () => {
		const { dbPath } = makeTempDb();
		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W4",
				actor: "pi",
				token: "token-w4",
			},
			{
				settings: { compaction: { keepRecentTokens: 1 } },
			},
		);

		// Seed a required rule using direct session turn via faux provider (with custom stream not needed for faux).
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "compaction.invariant",
						value: "Never run destructive migrations automatically",
						source_ref: "policy:db",
						scope: "workspace",
						kind: "rule",
						required: true,
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Stored invariant."),
			fauxAssistantMessage("Second turn completed."),
		]);
		await managed.harness.session.prompt("Store database invariant.");
		await managed.harness.session.prompt("Do one more turn before compacting.");

		const callsBeforeCompact = managed.harness.faux.state.callCount;
		// Fail loudly if compaction attempts any LLM stream call.
		managed.harness.session.agent.streamFunction = () => {
			throw new Error("Compaction must not invoke any LLM stream");
		};
		const result = await managed.harness.session.compact();

		expect(managed.harness.faux.state.callCount).toBe(callsBeforeCompact);
		expect(result.summary).toContain("Deterministic Agent Memory Compaction");
		expect(result.summary).toContain("compaction.invariant");
		expect(result.details).toMatchObject({
			source: "agent-memory",
			workspace: "W4",
			actor: "pi",
			requiredCount: 1,
		});
		// Transient injected memory context messages must never leak into persisted session entries.
		const persistedMemoryEntries = managed.harness.sessionManager
			.getEntries()
			.filter((entry) => entry.type === "custom_message" && entry.customType === AGENT_MEMORY_CUSTOM_TYPE);
		expect(persistedMemoryEntries).toHaveLength(0);
	});

	it("keeps governance commands host-only and runs propose -> decide -> feedback -> train -> replay -> activate -> rollback", async () => {
		const { dbPath } = makeTempDb();
		const managed = await createMemorySession({
			dbPath,
			workspace: "W5",
			actor: "pi",
			token: "token-w5",
		});

		// Governance operations must NOT be exposed as model tools.
		const registeredNames = managed.harness.session.getAllTools().map((tool) => tool.name);
		expect(registeredNames).toContain("memory_propose");
		expect(registeredNames).not.toContain("memory_decide");
		expect(registeredNames).not.toContain("memory_train");
		expect(registeredNames).not.toContain("memory_replay");
		expect(registeredNames).not.toContain("memory_activate");
		expect(registeredNames).not.toContain("memory_rollback");

		// Stage an untrusted proposal via model tool.
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_propose", {
						text: "主站失败就换备用站",
						source_ref: "chat:untrusted-1",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Proposal staged."),
		]);
		await managed.harness.session.prompt("Extract candidate fallback rule.");

		const proposeResult = JSON.parse(
			getMessageText(getToolResult(managed.harness, "memory_propose")),
		) as ProposeResult;
		const candidate = proposeResult.candidates[0];
		expect(candidate?.status).toBe("pending");
		expect(candidate?.cid).toBeDefined();

		// Untrusted proposal is NOT recalled before host/user /memory decide.
		const beforeDecide = await runMemoryCommand(managed, "recall download.fallback");
		expect(beforeDecide).not.toContain("download.fallback");

		// User/host approves via /memory decide.
		const decidedRaw = await runMemoryCommand(managed, `decide ${candidate?.cid} confirm`);
		const decided = JSON.parse(decidedRaw) as DecideResult;
		expect(decided.version).toBe(1);

		const afterDecide = await runMemoryCommand(managed, "recall download.fallback");
		expect(afterDecide).toContain("download.fallback");
		expect(afterDecide).toContain("secondary");

		// Build a related edge and collect 10 verified feedback samples to exercise train -> replay -> activate -> rollback.
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "mirror.secondary",
						value: "https://mirror.example.test",
						source_ref: "ops:mirror",
						scope: "workspace",
					}),
					fauxToolCall("memory_remember", {
						key: "mirror.competitor",
						value: "Lower priority fixed note",
						source_ref: "ops:fixed",
						scope: "workspace",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Created mirror nodes."),
		]);
		await managed.harness.session.prompt("Store mirror nodes.");
		const mirrorResults = managed.harness.session.messages
			.filter((message) => message.role === "toolResult" && message.toolName === "memory_remember")
			.map((message) => JSON.parse(getMessageText(message)) as RememberResult);
		const [secondaryNode, fixedNode] = mirrorResults;
		if (!secondaryNode || !fixedNode) throw new Error("expected mirror nodes");

		await runMemoryCommand(managed, `link ${decided.id} ${secondaryNode.id} related 0.9`);
		await runMemoryCommand(managed, `link ${decided.id} ${fixedNode.id} fixed 0.85`);

		// Record 10 distinct (request_id, evidence_ref) positive verified samples on secondaryNode so MIN_SAMPLES=10 is met.
		for (let idx = 0; idx < 10; idx++) {
			managed.harness.setResponses([
				fauxAssistantMessage([fauxToolCall("memory_recall", { entities: ["downloader"] })], {
					stopReason: "toolUse",
				}),
				fauxAssistantMessage(
					[
						fauxToolCall("memory_feedback", {
							stage: "verified",
							id: secondaryNode.id,
							version: 1,
							evidence_ref: `ci:run-${idx + 1}`,
							artifact_version: `v1.0.${idx + 1}`,
							check_result: "pass",
						}),
					],
					{ stopReason: "toolUse" },
				),
				fauxAssistantMessage(`Recorded sample ${idx + 1}.`),
			]);
			await managed.harness.session.prompt(`Verify downloader recall ${idx + 1}.`);
			if (idx === 0) {
				const graphPacket = getToolResult(managed.harness, "memory_recall").details as unknown as RecallPacket;
				expect(graphPacket.optional.map((item) => item.id)).toContain(secondaryNode.id);
			}
		}

		const trainRaw = await runMemoryCommand(managed, "train");
		const trained = JSON.parse(trainRaw) as TrainResult;
		expect(trained.positive).toBe(10);
		expect(trained.negative).toBe(0);
		expect(trained.weight).toBeGreaterThan(0.9);

		const replayCases = JSON.stringify([
			{
				query: { entities: ["downloader"], budget_tokens: 1024 },
				expected: secondaryNode.id,
			},
		]);
		const replayRaw = await runMemoryCommand(managed, `replay ${trained.policy_version} '${replayCases}'`);
		const report = JSON.parse(replayRaw) as ReplayReport;
		expect(report.passed).toBe(true);

		const activatedRaw = await runMemoryCommand(managed, `activate ${trained.policy_version}`);
		const activated = JSON.parse(activatedRaw) as PolicyActivationResult;
		expect(activated.policy_version).toBe(trained.policy_version);

		const rolledBackRaw = await runMemoryCommand(managed, "rollback");
		const rolledBack = JSON.parse(rolledBackRaw) as PolicyActivationResult;
		expect(rolledBack.policy_version).toBe("baseline");
	});

	it("degrades gracefully when the Python engine directory cannot be located", async () => {
		const { dir, dbPath } = makeTempDb();
		const managed = await createMemorySession({
			dbPath,
			engineDir: join(dir, "nonexistent-engine"),
		});
		managed.harness.setResponses([fauxAssistantMessage("Still works without engine.")]);

		await expect(managed.harness.session.prompt("Hello Pi")).resolves.toBeUndefined();
		expect(managed.harness.session.getLastAssistantText()).toBe("Still works without engine.");
	});

	it("purifies tool signals and deterministically extracts top-level business module directories", () => {
		const cwd = "/repo/project";

		// Generic filenames and generic tool names must not inject standalone noise.
		const readGeneric = extractToolSignals(
			"read",
			{ path: "/repo/project/src/billing/index.ts" },
			"export * from './config.ts';\nconst k = 'billing.retry_policy';",
			false,
			cwd,
		);
		expect(readGeneric.entities).toContain("src/billing/index.ts");
		expect(readGeneric.entities).toContain("billing.retry_policy");
		expect(readGeneric.entities).not.toContain("read");
		expect(readGeneric.entities).not.toContain("index.ts");
		expect(readGeneric.entities).not.toContain("config.ts");
		expect(readGeneric.moduleDir).toBe("src/billing");

		// Bare generic filename at root produces no filename entity and no moduleDir.
		const readRootConfig = extractToolSignals("read", { path: "./config.ts" }, "export default {};", false, cwd);
		expect(readRootConfig.entities).toEqual([]);
		expect(readRootConfig.moduleDir).toBeUndefined();

		// Bash errors extract concrete error codes/classes and normalized paths without generic tool/shell words.
		const hexRef = "0123456789abcdef0123456789abcdef";
		const bashFail = extractToolSignals(
			"bash",
			{ command: "pytest /repo/project/src/auth/main.py" },
			`AssertionError: token mismatch\nENOENT: missing ${hexRef}\nTS2339: bad property`,
			true,
			cwd,
		);
		expect(bashFail.refs).toContain(hexRef);
		expect(bashFail.entities).toContain("src/auth/main.py");
		expect(bashFail.entities).toContain("AssertionError");
		expect(bashFail.entities).toContain("ENOENT");
		expect(bashFail.entities).toContain("TS2339");
		expect(bashFail.entities).not.toContain("bash");
		expect(bashFail.entities).not.toContain("pytest");
		expect(bashFail.entities).not.toContain("main.py");
		expect(bashFail.entities).not.toContain("error");
		expect(bashFail.entities).not.toContain("bash:error");

		// Path normalization and deterministic module extraction across common repo layouts.
		expect(normalizeToolPath("/repo/project/src/billing/charge.py", cwd)).toBe("src/billing/charge.py");
		expect(extractModuleDir("/repo/project/src/billing/charge.py", cwd)).toBe("src/billing");
		expect(extractModuleDir("src/billing/sub/retry.py", cwd)).toBe("src/billing");
		expect(extractModuleDir("billing/charge.py", cwd)).toBe("billing");
		expect(extractModuleDir("packages/coding-agent/src/core/agent-session.ts", cwd)).toBe(
			"packages/coding-agent/src/core",
		);
		expect(extractModuleDir("src/billing", cwd)).toBe("src/billing");
		expect(extractModuleDir("src/index.ts", cwd)).toBeUndefined();
		expect(extractModuleDir("README.md", cwd)).toBeUndefined();

		// Static classification of read-only vs mutating shell commands.
		for (const cmd of [
			"git status",
			"git diff src/billing/charge.py",
			"git -C /repo --no-pager log --oneline -n 10 | head -n 5",
			"git show HEAD:README.md",
			'rg "score >= 40" src/billing',
			'grep -rn "=>" src/',
			"ls -la src/billing",
			"cat src/billing/charge.py | wc -l",
			"head -n 20 src/billing/charge.py",
			"tail -n 20 src/billing/charge.py",
			'find src -name "*.ts"',
			"pwd",
			"which node",
			"tree -L 2 src",
			"cd packages/coding-agent && git status",
			"PAGER=cat git diff 2>&1",
			"Get-ChildItem src\\billing",
			'Get-Content src\\billing\\charge.py | Select-String "retry"',
			"Get-Location",
		]) {
			expect(isReadOnlyShellCommand(cmd), `expected read-only: ${cmd}`).toBe(true);
		}

		for (const cmd of [
			"",
			"   ",
			"npm test",
			"pytest tests/test_billing.py",
			"git add .",
			'git commit -m "fix"',
			"git checkout main",
			"git diff --output=out.patch",
			"git branch new-feature",
			"cat src/a.ts > src/b.ts",
			"ls -la >> files.txt",
			"git status | tee status.txt",
			"git status && rm -rf tmp",
			"find src -delete",
			"find src -exec rm {} \\;",
			"ls $(touch injected)",
			"ls `touch injected`",
			"rm -rf dist",
		]) {
			expect(isReadOnlyShellCommand(cmd), `expected non-read-only: ${cmd}`).toBe(false);
		}
	});

	it("preserves main-task memory across 6+ read-only exploration calls while activating new file memories without generic tool noise", async () => {
		const { dbPath } = makeTempDb();
		const readTool: AgentTool = {
			name: "read",
			label: "read",
			description: "Read a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `contents of ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const grepTool: AgentTool = {
			name: "grep",
			label: "grep",
			description: "Search files.",
			parameters: Type.Object({ path: Type.String(), pattern: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `matches in ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const lsTool: AgentTool = {
			name: "ls",
			label: "ls",
			description: "List directory.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `entries of ${(params as { path: string }).path}` }],
				details: {},
			}),
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W6",
				actor: "pi",
				token: "token-w6",
				halfLife: 4,
			},
			{ tools: [readTool, grepTool, lsTool] },
		);

		// Seed main memory, helper file memory, and a noise trap tagged only with generic tool name "read".
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "billing.main_rule",
						value: "Charge calls must attach an idempotency key",
						source_ref: "seed:main",
						scope: "workspace",
						entities: ["src/billing/charge.py"],
					}),
					fauxToolCall("memory_remember", {
						key: "billing.helper_note",
						value: "Backoff helper caps retries at 3 attempts",
						source_ref: "seed:helper",
						scope: "workspace",
						entities: ["src/billing/backoff.py"],
					}),
					fauxToolCall("memory_remember", {
						key: "noise.generic_read",
						value: "Should never be activated by generic read tool name",
						source_ref: "seed:noise",
						scope: "workspace",
						entities: ["read", "grep", "ls"],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[
					fauxToolCall("memory_observe", {
						entities: ["src/billing/charge.py"],
						strength: 100,
						steps: 1,
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Seeded and focused main billing memory."),
		]);
		await managed.harness.session.prompt("Prepare billing context.");

		// Execute 7 consecutive read-only exploration calls across 4 turns within src/billing.
		const finalRequests: string[] = [];
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("read", { path: "src/billing/a.py" }),
					fauxToolCall("grep", { path: "src/billing", pattern: "charge_timeout" }),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[fauxToolCall("ls", { path: "src/billing" }), fauxToolCall("read", { path: "src/billing/b.py" })],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[
					fauxToolCall("read", { path: "src/billing/c.py" }),
					fauxToolCall("read", { path: "src/billing/backoff.py" }),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/d.py" })], { stopReason: "toolUse" }),
			(context) => {
				finalRequests.push(extractRequestText(context));
				return fauxAssistantMessage([fauxToolCall("memory_recall", {})], { stopReason: "toolUse" });
			},
			fauxAssistantMessage("Completed exploration."),
		]);
		await managed.harness.session.prompt("Investigate the timeout flow.");

		expect(finalRequests).toHaveLength(1);
		expect(finalRequests[0]).toContain("billing.main_rule");
		expect(finalRequests[0]).toContain("billing.helper_note");
		expect(finalRequests[0]).not.toContain("noise.generic_read");

		const packet = getToolResult(managed.harness, "memory_recall").details as unknown as RecallPacket;
		const byKey = new Map(packet.optional.map((item) => [item.key, item.score]));
		// Only before_agent_start decayed 1 step (100 * 2^(-1/4) ≈ 84.09); 7 read-only calls caused 0 extra decay.
		expect(byKey.get("billing.main_rule")).toBeCloseTo(100 * 2 ** (-1 / 4), 4);
		expect(byKey.get("billing.helper_note")).toBeCloseTo(80, 4);
		expect(byKey.has("noise.generic_read")).toBe(false);
	});

	it("advances decay on edit/bash tools and emits an automatic decay tick after 4 consecutive zero-decay turns", async () => {
		const { dbPath } = makeTempDb();
		const readTool: AgentTool = {
			name: "read",
			label: "read",
			description: "Read a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `read ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const editTool: AgentTool = {
			name: "edit",
			label: "edit",
			description: "Edit a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `edited ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const bashTool: AgentTool = {
			name: "bash",
			label: "bash",
			description: "Run shell command.",
			parameters: Type.Object({ command: Type.String() }),
			execute: async () => ({
				content: [{ type: "text", text: "tests passed" }],
				details: {},
			}),
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W7",
				actor: "pi",
				token: "token-w7",
				halfLife: 4,
				zeroDecayTurnLimit: 4,
			},
			{ tools: [readTool, editTool, bashTool] },
		);

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "task.anchor",
						value: "Anchor memory for decay clock verification",
						source_ref: "seed:anchor",
						scope: "workspace",
						entities: ["anchor_seed"],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[fauxToolCall("memory_observe", { entities: ["anchor_seed"], strength: 100, steps: 1 })],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Anchor ready."),
		]);
		await managed.harness.session.prompt("Seed anchor.");

		// Single autonomous prompt with 5 consecutive read turns:
		// - before_agent_start decays 1 step (100 -> 84.0896) and marks turn 0 as decayed.
		// - Turn 0 (read #1) clears turn-0 flag -> counter=0.
		// - Turns 1..4 (read #2..#5) are 4 consecutive zero-decay turns -> turn 4 turn_end emits steps=1 (84.0896 -> 70.7107).
		// - Turn 5 inspects score before edit/bash; Turn 6 runs edit (steps=1 -> 59.4604); Turn 7 runs bash (steps=1 -> 50.0).
		const observedScores: number[] = [];
		function captureScoreFromContext(context: TranscriptContext): void {
			const text = extractRequestText(context);
			const match = text.match(/score=([0-9.]+)\s+via=entity\]\s+task\.anchor/);
			if (match?.[1]) {
				observedScores.push(Number(match[1]));
			}
		}

		managed.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/f1.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/f2.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/f3.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/f4.py" })], { stopReason: "toolUse" }),
			(context) => {
				// Right before turn 4 runs (after 3 zero-decay turns): still 1 decay step (84.0896).
				captureScoreFromContext(context);
				return fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/f5.py" })], {
					stopReason: "toolUse",
				});
			},
			(context) => {
				// Right after turn 4 turn_end triggered the 4th zero-decay turn tick: 2 decay steps (70.7107).
				captureScoreFromContext(context);
				return fauxAssistantMessage([fauxToolCall("edit", { path: "src/billing/f5.py" })], {
					stopReason: "toolUse",
				});
			},
			(context) => {
				// Right after edit (steps=1): 3 decay steps (59.4604).
				captureScoreFromContext(context);
				return fauxAssistantMessage([fauxToolCall("bash", { command: "npm test" })], {
					stopReason: "toolUse",
				});
			},
			(context) => {
				// Right after bash (steps=1): 4 decay steps (50.0).
				captureScoreFromContext(context);
				return fauxAssistantMessage("Autonomous loop complete.");
			},
		]);
		await managed.harness.session.prompt("Run autonomous inspection, edit, and verification.");

		expect(observedScores).toHaveLength(4);
		expect(observedScores[0]).toBeCloseTo(100 * 2 ** (-1 / 4), 4);
		expect(observedScores[1]).toBeCloseTo(100 * 2 ** (-2 / 4), 4);
		expect(observedScores[2]).toBeCloseTo(100 * 2 ** (-3 / 4), 4);
		expect(observedScores[3]).toBeCloseTo(100 * 2 ** (-4 / 4), 4);
	});

	it("keeps accelerated decay (steps=2) after two consecutive file calls in single-run mode", async () => {
		const { dbPath } = makeTempDb();
		const readTool: AgentTool = {
			name: "read",
			label: "read",
			description: "Read a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `read ${(params as { path: string }).path}` }],
				details: {},
			}),
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W8",
				actor: "pi",
				token: "token-w8",
				maxTaskSlots: 1,
				halfLife: 4,
				zeroDecayTurnLimit: 10,
			},
			{ tools: [readTool] },
		);

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "billing.module_fact",
						value: "Billing charges require idempotency",
						source_ref: "seed:billing",
						scope: "workspace",
						entities: ["src/billing/charge.py"],
					}),
					fauxToolCall("memory_remember", {
						key: "auth.module_fact",
						value: "Auth sessions rotate refresh tokens",
						source_ref: "seed:auth",
						scope: "workspace",
						entities: ["src/auth/session.ts"],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/charge.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage("Billing module established."),
		]);
		await managed.harness.session.prompt("Inspect billing module.");

		// Prompt 2: before_agent_start decays billing.module_fact 1 step (80 -> 67.2717).
		// - One-off peek into src/shared/helpers.ts must NOT trigger switch decay.
		// - Returning to src/billing/retry.py resets pending switch streak.
		// - 1st call in src/auth/login.ts must NOT trigger switch decay yet.
		// - 2nd consecutive call in src/auth/session.ts triggers steps=2 decay (67.2717 -> 47.5683) and activates auth.module_fact at 80.
		const billingScores: number[] = [];
		let authScoreAfterSwitch: number | undefined;
		function readScore(context: TranscriptContext, key: string): number | undefined {
			const text = extractRequestText(context);
			const escaped = key.replace(".", "\\.");
			const match = text.match(new RegExp(`score=([0-9.]+)\\s+via=entity\\]\\s+${escaped}`));
			return match?.[1] ? Number(match[1]) : undefined;
		}

		managed.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("read", { path: "src/shared/helpers.ts" })], { stopReason: "toolUse" }),
			(context) => {
				const score = readScore(context, "billing.module_fact");
				if (score !== undefined) billingScores.push(score);
				return fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/retry.py" })], {
					stopReason: "toolUse",
				});
			},
			fauxAssistantMessage([fauxToolCall("read", { path: "src/auth/login.ts" })], { stopReason: "toolUse" }),
			(context) => {
				const score = readScore(context, "billing.module_fact");
				if (score !== undefined) billingScores.push(score);
				return fauxAssistantMessage([fauxToolCall("read", { path: "src/auth/session.ts" })], {
					stopReason: "toolUse",
				});
			},
			(context) => {
				const score = readScore(context, "billing.module_fact");
				if (score !== undefined) billingScores.push(score);
				authScoreAfterSwitch = readScore(context, "auth.module_fact");
				return fauxAssistantMessage("Switched cleanly to auth module.");
			},
		]);
		await managed.harness.session.prompt("Continue debugging across files.");

		const expectedAfterPrompt = 80 * 2 ** (-1 / 4);
		const expectedAfterSwitch = expectedAfterPrompt * 2 ** (-2 / 4);
		expect(billingScores).toHaveLength(3);
		expect(billingScores[0]).toBeCloseTo(expectedAfterPrompt, 4);
		expect(billingScores[1]).toBeCloseTo(expectedAfterPrompt, 4);
		expect(billingScores[2]).toBeCloseTo(expectedAfterSwitch, 4);
		expect(authScoreAfterSwitch).toBeCloseTo(80, 4);
	});

	it("caps regular automatic decay at 1 step per turn across 6 same-module edit/write/bash calls while still activating file neighbors", async () => {
		const { dbPath } = makeTempDb();
		const readTool: AgentTool = {
			name: "read",
			label: "read",
			description: "Read a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `read ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const editTool: AgentTool = {
			name: "edit",
			label: "edit",
			description: "Edit a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `edited ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const writeTool: AgentTool = {
			name: "write",
			label: "write",
			description: "Write a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `wrote ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const bashTool: AgentTool = {
			name: "bash",
			label: "bash",
			description: "Run a shell command.",
			parameters: Type.Object({ command: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `ran ${(params as { command: string }).command}` }],
				details: {},
			}),
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W9",
				actor: "pi",
				token: "token-w9",
				halfLife: 4,
				hops: 2,
			},
			{ tools: [readTool, editTool, writeTool, bashTool] },
		);

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "billing.main_task",
						value: "Keep charge pipeline idempotent under retries",
						source_ref: "seed:main",
						scope: "workspace",
						entities: ["billing_anchor"],
					}),
					fauxToolCall("memory_remember", {
						key: "billing.retry_file",
						value: "Retry helper uses jittered exponential backoff",
						source_ref: "seed:retry",
						scope: "workspace",
						entities: ["src/billing/retry.py"],
					}),
					fauxToolCall("memory_remember", {
						key: "billing.retry_neighbor",
						value: "Dead-letter queue captures exhausted charge attempts",
						source_ref: "seed:dlq",
						scope: "workspace",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/charge.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage(
				[fauxToolCall("memory_observe", { entities: ["billing_anchor"], strength: 100, steps: 1 })],
				{
					stopReason: "toolUse",
				},
			),
			fauxAssistantMessage("Main billing context ready."),
		]);
		await managed.harness.session.prompt("Seed billing task.");

		const remembered = managed.harness.session.messages
			.filter((message) => message.role === "toolResult" && message.toolName === "memory_remember")
			.map((message) => JSON.parse(getMessageText(message)) as RememberResult);
		const retryNode = remembered[1];
		const neighborNode = remembered[2];
		if (!retryNode || !neighborNode) throw new Error("expected retry and neighbor memories");
		await runMemoryCommand(managed, `link ${retryNode.id} ${neighborNode.id} related 0.9`);

		// Prompt 2:
		// - before_agent_start applies 1 regular step (100 -> 84.0896).
		// - Turn 0 runs 6 parallel same-module edit/write/bash calls: all cap to steps=0 while still activating retry_file + neighbor.
		// - Turn 1 runs 3 parallel same-module edit/write/bash calls without before_agent_start: only 1 regular step applies (84.0896 -> 70.7107).
		const mainScores: number[] = [];
		let retryFileScore: number | undefined;
		let neighborScore: number | undefined;
		function extractScore(context: TranscriptContext, key: string): number | undefined {
			const text = extractRequestText(context);
			const escaped = key.replace(".", "\\.");
			const match = text.match(new RegExp(`score=([0-9.]+)\\s+via=entity(?:\\s+rel=[^\\]]+)?\\]\\s+${escaped}`));
			return match?.[1] ? Number(match[1]) : undefined;
		}

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("edit", { path: "src/billing/charge.py" }),
					fauxToolCall("edit", { path: "src/billing/retry.py" }),
					fauxToolCall("write", { path: "src/billing/guard.py" }),
					fauxToolCall("bash", { command: "pytest tests/test_billing.py" }),
					fauxToolCall("edit", { path: "src/billing/backoff.py" }),
					fauxToolCall("bash", { command: "npm test" }),
				],
				{ stopReason: "toolUse" },
			),
			(context) => {
				const score = extractScore(context, "billing.main_task");
				if (score !== undefined) mainScores.push(score);
				retryFileScore = extractScore(context, "billing.retry_file");
				neighborScore = extractScore(context, "billing.retry_neighbor");
				return fauxAssistantMessage(
					[
						fauxToolCall("edit", { path: "src/billing/guard.py" }),
						fauxToolCall("write", { path: "src/billing/metrics.py" }),
						fauxToolCall("bash", { command: "npm test" }),
					],
					{ stopReason: "toolUse" },
				);
			},
			(context) => {
				const score = extractScore(context, "billing.main_task");
				if (score !== undefined) mainScores.push(score);
				return fauxAssistantMessage("Completed edit and test loop.");
			},
		]);
		await managed.harness.session.prompt("Update the billing retry flow and verify tests.");

		expect(mainScores).toHaveLength(2);
		expect(mainScores[0]).toBeCloseTo(100 * 2 ** (-1 / 4), 4);
		expect(mainScores[1]).toBeCloseTo(100 * 2 ** (-2 / 4), 4);
		expect(retryFileScore).toBeCloseTo(80, 4);
		expect(neighborScore).toBeCloseTo(72, 4);
	});

	it("treats read-only bash inspection commands as steps=0 and triggers turn_end fallback after 4 consecutive zero-decay turns", async () => {
		const { dbPath } = makeTempDb();
		const bashTool: AgentTool = {
			name: "bash",
			label: "bash",
			description: "Run a shell command.",
			parameters: Type.Object({ command: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `output of ${(params as { command: string }).command}` }],
				details: {},
			}),
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W10",
				actor: "pi",
				token: "token-w10",
				halfLife: 4,
				zeroDecayTurnLimit: 4,
			},
			{ tools: [bashTool] },
		);

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "task.anchor",
						value: "Primary anchor preserved across read-only shell checks",
						source_ref: "seed:anchor",
						scope: "workspace",
						entities: ["anchor_seed"],
					}),
					fauxToolCall("memory_remember", {
						key: "billing.diff_note",
						value: "Diff target requires backward-compatible schema migration",
						source_ref: "seed:diff",
						scope: "workspace",
						entities: ["src/billing/diff_target.py"],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[fauxToolCall("memory_observe", { entities: ["anchor_seed"], strength: 100, steps: 1 })],
				{
					stopReason: "toolUse",
				},
			),
			fauxAssistantMessage("Seeded anchor and diff note."),
		]);
		await managed.harness.session.prompt("Seed anchor.");

		const anchorScores: number[] = [];
		const diffNoteScores: number[] = [];
		function captureScores(context: TranscriptContext): void {
			const text = extractRequestText(context);
			const anchorMatch = text.match(/score=([0-9.]+)\s+via=entity\]\s+task\.anchor/);
			if (anchorMatch?.[1]) anchorScores.push(Number(anchorMatch[1]));
			const diffMatch = text.match(/score=([0-9.]+)\s+via=entity\]\s+billing\.diff_note/);
			if (diffMatch?.[1]) diffNoteScores.push(Number(diffMatch[1]));
		}

		managed.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("bash", { command: "git status" })], { stopReason: "toolUse" }),
			fauxAssistantMessage([fauxToolCall("bash", { command: "git diff src/billing/diff_target.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("bash", { command: 'rg "score >= 40" src/billing' })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("bash", { command: "git log --oneline -n 5 | head -n 3" })], {
				stopReason: "toolUse",
			}),
			(context) => {
				// Before turn 4 ends (3 consecutive zero-decay turns so far): no decay beyond before_agent_start.
				captureScores(context);
				return fauxAssistantMessage([fauxToolCall("bash", { command: "ls -la src/billing && pwd" })], {
					stopReason: "toolUse",
				});
			},
			(context) => {
				// After turn 4 turn_end reached 4 consecutive zero-decay turns: automatic fallback steps=1 applied.
				captureScores(context);
				return fauxAssistantMessage("Read-only shell inspection complete.");
			},
		]);
		await managed.harness.session.prompt("Inspect repository state.");

		expect(anchorScores).toHaveLength(2);
		expect(anchorScores[0]).toBeCloseTo(100 * 2 ** (-1 / 4), 4);
		expect(anchorScores[1]).toBeCloseTo(100 * 2 ** (-2 / 4), 4);
		expect(diffNoteScores).toHaveLength(2);
		expect(diffNoteScores[0]).toBeCloseTo(80, 4);
		expect(diffNoteScores[1]).toBeCloseTo(80 * 2 ** (-1 / 4), 4);
	});

	it("allows a confirmed single-run module change to penetrate the single-turn regular decay cap", async () => {
		const { dbPath } = makeTempDb();
		const readTool: AgentTool = {
			name: "read",
			label: "read",
			description: "Read a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `read ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const editTool: AgentTool = {
			name: "edit",
			label: "edit",
			description: "Edit a file sequentially.",
			executionMode: "sequential",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `edited ${(params as { path: string }).path}` }],
				details: {},
			}),
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W11",
				actor: "pi",
				token: "token-w11",
				maxTaskSlots: 1,
				halfLife: 4,
				moduleSwitchStreak: 2,
				moduleSwitchSteps: 2,
			},
			{ tools: [readTool, editTool] },
		);

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "billing.anchor",
						value: "Billing anchor memory",
						source_ref: "seed:billing",
						scope: "workspace",
						entities: ["billing_only_anchor"],
					}),
					fauxToolCall("memory_remember", {
						key: "auth.target",
						value: "Auth session rotates refresh tokens on reuse",
						source_ref: "seed:auth",
						scope: "workspace",
						entities: ["src/auth/session.ts"],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage([fauxToolCall("read", { path: "src/billing/charge.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage(
				[fauxToolCall("memory_observe", { entities: ["billing_only_anchor"], strength: 100, steps: 1 })],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Billing anchor established."),
		]);
		await managed.harness.session.prompt("Establish billing anchor.");

		// Prompt 2:
		// - before_agent_start applies 1 regular step (100 -> 84.0896) and marks regularDecayAppliedInCurrentTurn=true.
		// - Same Turn 0 runs 4 sequential edits:
		//   1. src/billing/retry.py -> capped (steps=0)
		//   2. src/auth/login.ts -> 1st hit in src/auth, not confirmed yet, capped (steps=0)
		//   3. src/auth/session.ts -> 2nd consecutive hit in src/auth -> switchedModule=true -> penetrates cap (steps=2) and activates auth.target (80)
		//   4. src/auth/tokens.ts -> same new module src/auth, capped (steps=0), so auth.target stays at 80
		let billingScoreAfterTurn: number | undefined;
		let authScoreAfterTurn: number | undefined;
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("edit", { path: "src/billing/retry.py" }),
					fauxToolCall("edit", { path: "src/auth/login.ts" }),
					fauxToolCall("edit", { path: "src/auth/session.ts" }),
					fauxToolCall("edit", { path: "src/auth/tokens.ts" }),
				],
				{ stopReason: "toolUse" },
			),
			(context) => {
				const text = extractRequestText(context);
				const billingMatch = text.match(/score=([0-9.]+)\s+via=entity\]\s+billing\.anchor/);
				const authMatch = text.match(/score=([0-9.]+)\s+via=entity\]\s+auth\.target/);
				billingScoreAfterTurn = billingMatch?.[1] ? Number(billingMatch[1]) : undefined;
				authScoreAfterTurn = authMatch?.[1] ? Number(authMatch[1]) : undefined;
				return fauxAssistantMessage("Switched into auth within the same turn.");
			},
		]);
		await managed.harness.session.prompt("Adjust billing and move into auth.");

		expect(billingScoreAfterTurn).toBeCloseTo(100 * 2 ** (-3 / 4), 4);
		expect(authScoreAfterTurn).toBeCloseTo(80, 4);
	});

	it("does not cap explicit memory_observe(steps=12) calls even after regular turn decay has already run", async () => {
		const { dbPath } = makeTempDb();
		const managed = await createMemorySession({
			dbPath,
			workspace: "W12",
			actor: "pi",
			token: "token-w12",
			halfLife: 4,
		});

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "legacy.focus",
						value: "Legacy rollout note",
						source_ref: "seed:legacy",
						scope: "workspace",
						entities: ["legacy_seed"],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage(
				[fauxToolCall("memory_observe", { entities: ["legacy_seed"], strength: 100, steps: 1 })],
				{
					stopReason: "toolUse",
				},
			),
			fauxAssistantMessage("Legacy focus seeded."),
		]);
		await managed.harness.session.prompt("Seed legacy focus.");

		// Prompt 2: before_agent_start already runs regular decay (steps=1), yet explicit memory_observe(steps=12)
		// in the very same turn must execute unconstrained and evict legacy.focus (< 20).
		const nextTurnRequests: string[] = [];
		managed.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("memory_observe", { entities: ["unrelated_topic"], steps: 12 })], {
				stopReason: "toolUse",
			}),
			(context) => {
				nextTurnRequests.push(extractRequestText(context));
				return fauxAssistantMessage([fauxToolCall("memory_recall", { keys: ["legacy.focus"] })], {
					stopReason: "toolUse",
				});
			},
			fauxAssistantMessage("Old working set evicted while long-term record remains."),
		]);
		await managed.harness.session.prompt("Switch completely to a fresh topic.");

		expect(nextTurnRequests).toHaveLength(1);
		expect(nextTurnRequests[0]).not.toContain("legacy.focus");
		const recalled = getToolResult(managed.harness, "memory_recall").details as unknown as RecallPacket;
		expect(recalled.optional.map((item) => item.key)).toContain("legacy.focus");
		expect(recalled.optional[0]?.value).toBe("Legacy rollout note");
	});

	it("moves the whole confirmed file streak, freezes the old run, and restores its module binding after restart", async () => {
		const { dbPath } = makeTempDb();
		const read: AgentTool = {
			name: "read",
			label: "read",
			description: "Inspect a file",
			parameters: Type.Object({ path: Type.String() }),
			execute: async () => ({ content: [{ type: "text", text: "OK" }], details: {} }),
		};
		const options = { dbPath, workspace: "slots", sessionId: "parallel", token: "token-slots" };
		const first = await createMemorySession(options, { tools: [read] });
		const file = (path: string) => fauxToolCall("read", { path });
		const billing = await focus(first, "billing.main", ["billing_task", "src/billing/charge.py"]);
		first.harness.setResponses([
			fauxAssistantMessage(
				["login", "session"].map((name) =>
					fauxToolCall("memory_remember", {
						key: `auth.${name}`,
						entities: [`src/auth/${name}.ts`],
						value: name,
						source_ref: "test:auth",
					}),
				),
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage([file("src/billing/charge.py")], { stopReason: "toolUse" }),
			fauxAssistantMessage([file("src/auth/login.ts"), file("src/auth/session.ts")], { stopReason: "toolUse" }),
			fauxAssistantMessage("Done"),
		]);
		await first.harness.session.prompt("billing_task");
		const tasks = await taskList(first);
		expect(tasks.map((task) => task.run_id)).toEqual(["module/src/auth", "default"]);
		expect(tasks[0].keys.toSorted()).toEqual(["auth.login", "auth.session"]);
		expect(tasks[1]).toMatchObject({ state: "frozen", active_count: 1, keys: ["billing.main"] });
		const audit = JSON.parse(await runMemoryCommand(first, "audit")) as AuditResult;
		expect(audit.trace.map((entry) => entry.id)).not.toContain(billing);
		expect(audit.usage.map((entry) => entry.id)).not.toContain(billing);
		expect(await runMemoryCommand(first, "recall")).not.toContain("billing.main");
		await shutdownSession(first);

		const second = await createMemorySession(options, { tools: [read] });
		expect(await taskList(second)).toEqual(tasks);
		second.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("memory_observe", { steps: 12 })], { stopReason: "toolUse" }),
			fauxAssistantMessage([file("src/billing/one.py")], { stopReason: "toolUse" }),
			fauxAssistantMessage([file("src/billing/two.py")], { stopReason: "toolUse" }),
			fauxAssistantMessage("Resumed"),
		]);
		await second.harness.session.prompt("继续");
		const resumed = await taskList(second);
		expect(resumed.map((task) => task.run_id)).toEqual(["default", "module/src/auth"]);
		expect(resumed[1].active_count).toBe(0);
		expect(await runMemoryCommand(second, "recall")).toMatch(/score=100 via=entity\] billing\.main/);
	});

	it("evicts the least recent run after back, restores empty named slots, and retains long-term records", async () => {
		const { dbPath } = makeTempDb();
		const options = { dbPath, workspace: "slots", token: "token-lru", sessionId: "restart", autoObserve: false };
		const first = await createMemorySession(options);
		expect(await runMemoryCommand(first, "back")).toContain("No previous task");
		expect(await runMemoryCommand(first, "task")).toContain("Usage");
		await runMemoryCommand(first, "task A");
		await focus(first, "old.entry", ["old_anchor"]);
		await runMemoryCommand(first, "task B");
		await runMemoryCommand(first, "task C");
		await runMemoryCommand(first, "back");
		expect((await taskList(first)).map((t) => t.run_id)).toEqual(["B", "C", "A"]);
		await runMemoryCommand(first, "task D review");
		const order = await taskList(first);
		expect(order.map((t) => t.run_id)).toEqual(["D review", "B", "C"]);
		expect(order.map((t) => t.state)).toEqual(["foreground", "frozen", "frozen"]);
		expect(await runMemoryCommand(first, "status")).toContain("tasks: 3/3");
		await shutdownSession(first);

		const resumed = await createMemorySession(options);
		expect(await taskList(resumed)).toEqual(order);
		await runMemoryCommand(resumed, "task A");
		expect((await taskList(resumed))[0].active_count).toBe(0);
		expect(await runMemoryCommand(resumed, "recall")).not.toContain("old.entry");
		expect(await runMemoryCommand(resumed, "recall old.entry")).toContain("old.entry");
		const isolated = await createMemorySession({ ...options, sessionId: "another" });
		expect((await taskList(isolated)).map((task) => task.run_id)).toEqual(["default"]);
	});

	it("stages an unverified fix only on eviction and keeps it out of recall until approval", async () => {
		const { dbPath } = makeTempDb();
		const managed = await createMemorySession({
			dbPath,
			workspace: "slots",
			sessionId: "evict-fix",
			runId: "A",
			maxTaskSlots: 3,
		});
		const runner = managed.harness.session.extensionRunner;
		await runner.emitToolResult({
			type: "tool_result",
			toolCallId: "failed-edit",
			toolName: "edit",
			input: { path: "src/billing/charge.py" },
			content: [{ type: "text", text: "ENOENT" }],
			isError: true,
			details: undefined,
		});
		await runner.emitToolResult({
			type: "tool_result",
			toolCallId: "successful-edit",
			toolName: "edit",
			input: { path: "src/billing/retry.py" },
			content: [{ type: "text", text: "OK" }],
			isError: false,
			details: undefined,
		});
		await runMemoryCommand(managed, "task B");
		await runMemoryCommand(managed, "task C");
		expect(JSON.parse(await runMemoryCommand(managed, "proposals"))).toEqual({ proposals: [] });
		await runMemoryCommand(managed, "task D");
		expect((await taskList(managed)).map((task) => task.run_id)).toEqual(["D", "C", "B"]);

		const { proposals } = JSON.parse(await runMemoryCommand(managed, "proposals")) as ProposalsListResult;
		expect(proposals).toHaveLength(1);
		const [proposal] = proposals;
		expect(proposal.status).toBe("pending");
		expect(proposal.source_ref).toMatch(/^pi:auto-evict:A:[\da-f-]{36} unverified evicted_from: A$/);
		expect(proposal.value).toMatchObject({
			trigger: "fix_unverified",
			evicted_from: "A",
			editedFiles: ["src/billing/retry.py"],
			errorIdentifiers: ["ENOENT"],
			failurePaths: ["src/billing/charge.py"],
			moduleDir: "src/billing",
			failedCommand: null,
		});
		expect(proposal.links).toEqual([]);
		expect(await runMemoryCommand(managed, `recall ${proposal.key}`)).toBe("No matching or active memories.");
		await runMemoryCommand(managed, `decide ${proposal.cid} confirm`);
		expect(await runMemoryCommand(managed, `recall ${proposal.key}`)).toContain(proposal.key);
	});

	it("warns once on eviction of an unedited failure without creating a proposal", async () => {
		const { dbPath } = makeTempDb();
		const managed = await createMemorySession({
			dbPath,
			workspace: "slots",
			sessionId: "evict-failure",
			runId: "A",
			maxTaskSlots: 3,
		});
		await managed.harness.session.extensionRunner.emitToolResult({
			type: "tool_result",
			toolCallId: "failed-check",
			toolName: "bash",
			input: { command: "pytest" },
			content: [{ type: "text", text: "TimeoutError: ETIMEDOUT" }],
			isError: true,
			details: undefined,
		});
		await runMemoryCommand(managed, "task B");
		await runMemoryCommand(managed, "task C");
		expect(managed.notifications.filter((entry) => entry.level === "warning")).toHaveLength(0);
		await runMemoryCommand(managed, "task D");
		const warnings = managed.notifications.filter((entry) => entry.level === "warning");
		expect(warnings).toHaveLength(1);
		expect(warnings[0].message).toContain("task A");
		expect(warnings[0].message).toContain("TimeoutError");
		expect(warnings[0].message).toContain("ETIMEDOUT");
		await runMemoryCommand(managed, "task E"); // B has no failure to report.
		expect(managed.notifications.filter((entry) => entry.level === "warning")).toEqual(warnings);
		expect(JSON.parse(await runMemoryCommand(managed, "proposals all"))).toEqual({ proposals: [] });
	});

	it("warns and still prunes after a proposal write fails under the new foreground identity", async () => {
		const { dbPath } = makeTempDb();
		const sessionId = "evict-write-failure";
		const managed = await createMemorySession({ dbPath, workspace: "slots", sessionId, runId: "A", maxTaskSlots: 3 });
		const runner = managed.harness.session.extensionRunner;
		await runner.emitToolResult({
			type: "tool_result",
			toolCallId: "failed-test",
			toolName: "bash",
			input: { command: "pytest src/billing/test_charge.py" },
			content: [{ type: "text", text: "TimeoutError" }],
			isError: true,
			details: undefined,
		});
		await runner.emitToolResult({
			type: "tool_result",
			toolCallId: "write",
			toolName: "write",
			input: { path: "src/billing/charge.py" },
			content: [{ type: "text", text: "OK" }],
			isError: false,
			details: undefined,
		});
		await runMemoryCommand(managed, "task B");
		await runMemoryCommand(managed, "task C");

		const original = AgentMemoryBridge.prototype.call;
		const calls = vi.spyOn(AgentMemoryBridge.prototype, "call").mockImplementation(function (
			this: AgentMemoryBridge,
			op,
			identity,
			payload,
		) {
			if (identity.session === sessionId && op === "propose") return Promise.reject(new Error("storage"));
			return original.call(this, op, identity, payload);
		});
		try {
			expect(await runMemoryCommand(managed, "task D")).toContain("Foreground task: D");
			const operations = calls.mock.calls.filter(([, identity]) => identity.session === sessionId);
			expect(operations.map(([op, identity]) => [op, identity.runId])).toEqual([
				["observe", "D"],
				["propose", "D"],
				["prune_runs", "D"],
			]);
			expect(operations[1][2]?.text).toContain('"failedCommand":"pytest src/billing/test_charge.py"');
		} finally {
			calls.mockRestore();
		}
		expect(managed.notifications.filter((entry) => entry.level === "warning")).toEqual([
			{ level: "warning", message: expect.stringContaining("evicted task A") },
		]);
		expect((await taskList(managed)).map((task) => task.run_id)).toEqual(["D", "C", "B"]);
		expect(JSON.parse(await runMemoryCommand(managed, "proposals all"))).toEqual({ proposals: [] });
	});

	it("ignores generic prompt fragments, resumes an exclusive signal with no score change and persists the new order", async () => {
		const { dbPath } = makeTempDb();
		const options = { dbPath, sessionId: "wake", workspace: "slots", token: "token-wake" };
		const managed = await createMemorySession(options);
		const oldId = await focus(
			managed,
			"payment.incident",
			["gateway_probe", "index.ts", "index", "read", "bash", "main.py"],
			87,
		);
		await runMemoryCommand(managed, "task docs");
		await focus(managed, "docs.review", ["manual_update"]);
		await runMemoryCommand(managed, "task auth");
		await focus(managed, "auth.session", ["session_rotate"]);
		const before = await taskList(managed);
		await captureMemory(managed, "read index.ts bash main.py");
		const afterNoise = await taskList(managed);
		expect(afterNoise[0].run_id).toBe("auth");
		expect(afterNoise[2]).toEqual(before[2]);
		expect(afterNoise[0].keys).toEqual(["auth.session"]);
		await captureMemory(managed, "继续查 gateway_probe");
		const awake = await taskList(managed);
		expect(awake.map((t) => t.run_id)).toEqual(["default", "auth", "docs"]);
		expect(awake[0].seq).toBeGreaterThan(afterNoise[0].seq);
		expect(await runMemoryCommand(managed, "recall")).toMatch(/score=87 via=entity\] payment\.incident/);
		await shutdownSession(managed);

		const second = await createMemorySession(options);
		expect(await taskList(second)).toEqual(awake);
		await runMemoryCommand(second, "back");
		expect((await taskList(second))[0].run_id).toBe("auth");
		expect(await runMemoryCommand(second, "recall")).toMatch(/score=84\.0896\d* via=entity\] auth\.session/);
		await captureMemory(second, `继续 ${oldId}`);
		expect((await taskList(second))[0].run_id).toBe("default");
		await captureMemory(second, "docs.review");
		expect((await taskList(second))[0].run_id).toBe("docs");
	});

	it("does not transfer shared aliases and lets two independent hits outweigh a foreground hit", async () => {
		const { dbPath } = makeTempDb();
		const managed = await createMemorySession({ dbPath, workspace: "slots", token: "token-shared" });
		await focus(managed, "billing.issue", ["billing_probe", "invoice_retry", "service_flag"]);
		await runMemoryCommand(managed, "task auth");
		await focus(managed, "auth.issue", ["auth_probe", "service_flag"]);
		await captureMemory(managed, "service_flag");
		const unchanged = await taskList(managed);
		expect(unchanged[0]).toMatchObject({ run_id: "auth", keys: ["auth.issue"] });
		await captureMemory(managed, "auth_probe billing_probe invoice_retry");
		const switched = await taskList(managed);
		expect(switched[0]).toMatchObject({ run_id: "default", keys: ["billing.issue"] });
		expect(switched[1].seq).toBe(unchanged[0].seq);
	});

	it("keeps a failed check with its task until that task is resumed and verified", async () => {
		const { dbPath } = makeTempDb();
		let fail = true;
		const edit: AgentTool = {
			name: "edit",
			label: "edit",
			description: "Edit a file",
			parameters: Type.Object({ path: Type.String() }),
			execute: async () => ({ content: [{ type: "text", text: "OK" }], details: {} }),
		};
		const bash: AgentTool = {
			name: "bash",
			label: "bash",
			description: "Run a test",
			parameters: Type.Object({ command: Type.String() }),
			execute: async () => {
				if (fail) {
					fail = false;
					throw new Error("src/billing/retry.py TimeoutError");
				}
				return { content: [{ type: "text", text: "OK" }], details: {} };
			},
		};
		const managed = await createMemorySession(
			{ dbPath, workspace: "slots", token: "token-episode" },
			{ tools: [edit, bash], settings: { compaction: { keepRecentTokens: 1 } } },
		);
		const check = () =>
			fauxAssistantMessage([fauxToolCall("bash", { command: "pytest" })], { stopReason: "toolUse" });
		managed.harness.setResponses([
			check(),
			fauxAssistantMessage([fauxToolCall("edit", { path: "src/billing/retry.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage("Done"),
		]);
		await managed.harness.session.prompt("排查");
		await runMemoryCommand(managed, "task docs");
		managed.harness.setResponses([check(), fauxAssistantMessage("Done")]);
		await managed.harness.session.prompt("文档");
		await managed.harness.session.compact();
		expect(JSON.parse(await runMemoryCommand(managed, "proposals"))).toEqual({ proposals: [] });
		await runMemoryCommand(managed, "back");
		managed.harness.setResponses([check(), fauxAssistantMessage("Done")]);
		await managed.harness.session.prompt("重新验证");
		const staged = JSON.parse(await runMemoryCommand(managed, "proposals")) as ProposalsListResult;
		expect(staged.proposals.map((p) => p.key)).toEqual(["experience.billing.timeouterror"]);
	});

	it("adds only the preceding task's best summaries after the packet without affecting audit, exposure or compaction", async () => {
		const { dbPath } = makeTempDb();
		const options = { dbPath, sessionId: "tail", workspace: "slots", token: "token-tail", autoObserve: false };
		const managed = await createMemorySession(options, { settings: { compaction: { keepRecentTokens: 1 } } });
		await focus(managed, "older.note", ["older_note"]);
		await runMemoryCommand(managed, "task original");
		const top = await focus(managed, "old.peak", ["old_peak"], 99);
		const next = await focus(managed, "old.next", ["old_next"], 92);
		await focus(managed, "old.low", ["old_low"], 65);
		await runMemoryCommand(managed, "task current");
		const active = await focus(managed, "current.anchor", ["current_anchor"]);
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "rule.pinned",
						value: "Always required",
						required: true,
						source_ref: "test:policy",
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Done"),
		]);
		await managed.harness.session.prompt("固定规则");
		const pinned = (JSON.parse(getMessageText(getToolResult(managed.harness, "memory_remember"))) as RememberResult)
			.id;
		const content = await captureMemory(managed, "刚才那个呢");
		const [packet, tail] = content.split("[Previous Task Summary]");
		expect(packet).toContain("[required] rule.pinned");
		expect(packet).toContain("current.anchor");
		expect(packet.trimEnd().endsWith("</agent-memory>")).toBe(true);
		expect(packet).not.toContain("old.peak");
		expect(tail.match(/\[summary\]/g)).toHaveLength(2);
		expect(tail).toContain("[summary] old.peak");
		expect(tail).toContain("[summary] old.next");
		expect(tail).not.toContain("old.low");
		expect(tail).not.toContain("older.note");
		expect(tail).not.toContain("private trailing information");
		const audit = JSON.parse(await runMemoryCommand(managed, "audit")) as AuditResult;
		expect(audit.trace.map((entry) => entry.id)).toEqual([pinned, active]);
		expect(audit.usage.map((entry) => entry.id)).toEqual([pinned, active]);
		const summary = await managed.harness.session.compact();
		expect(summary.summary).not.toContain("old.peak");
		expect(summary.summary).not.toContain("[Previous Task Summary]");
		const tokens = Number(packet.match(/tokens="(\d+)\//)?.[1]);
		expect(tokens).toBeGreaterThan(0);
		await shutdownSession(managed);

		const tight = await createMemorySession({ ...options, budgetTokens: tokens });
		const tightContent = await captureMemory(tight, "继续");
		expect(tightContent).toContain("current.anchor");
		expect(tightContent).toContain("[required] rule.pinned");
		expect(tightContent).not.toContain("[Previous Task Summary]");
		await shutdownSession(tight);
		const one = await createMemorySession({ ...options, previousTaskMaxItems: 1 });
		expect(await captureMemory(one, "继续")).toContain("[summary] old.peak");
		await runMemoryCommand(one, `forget ${top} obsolete`);
		const filtered = await captureMemory(one, "继续");
		expect(filtered).not.toContain("old.peak");
		expect(filtered).toContain("[summary] old.next");
		expect(filtered).not.toContain("old.low");
		await runMemoryCommand(one, `forget ${next} obsolete`);
		expect(await captureMemory(one, "继续")).toContain("[summary] old.low");
	});

	it("accounts for UTF-8 and the entire tail header, removes duplicate IDs and respects the optional-only cap", async () => {
		const packet: RecallPacket = {
			request_id: "rid",
			policy_version: "baseline",
			status: "ok",
			tokens: 0,
			budget_tokens: 1024,
			required_tokens: 0,
			required: [],
			optional: [],
			truncated: false,
			visited: [],
		};
		const previous = {
			items: [{ id: "old", key: "old.note", score: 90, entities: [], summary: "记".repeat(32) }],
			budgetRatio: 0.15,
			maxItems: 2,
		};
		const tail = formatRecallContext(packet, previous);
		expect(tail).toContain("[summary] old.note");
		const cost = Math.ceil(Buffer.byteLength(`\n${tail}`) / 3);
		const required = {
			id: "old",
			key: "pinned",
			version: 1,
			path: [],
			matched_by: "required",
			score: 100,
			source_ref: "test",
			relations: [],
			tokens: 100,
			value: "pinned",
		};
		expect(
			formatRecallContext({ ...packet, required: [required], required_tokens: 100, tokens: 100 }, previous),
		).not.toContain("[Previous Task Summary]");
		const charged = { ...packet, required: [{ ...required, id: "rule" }], required_tokens: 100, tokens: 100 };
		expect(formatRecallContext({ ...charged, tokens: 1024 - cost }, previous)).toContain("[Previous Task Summary]");
		expect(formatRecallContext({ ...charged, tokens: 1025 - cost }, previous)).not.toContain(
			"[Previous Task Summary]",
		);
		expect(
			formatRecallContext({ ...charged, required_tokens: 800, tokens: 800 }, { ...previous, budgetRatio: 1 }),
		).not.toContain("[Previous Task Summary]");
		expect(formatRecallContext({ ...packet, status: "insufficient_budget" }, previous)).not.toContain(
			"[Previous Task Summary]",
		);
		expect(formatRecallContext(packet, { ...previous, budgetRatio: 0 })).toBeUndefined();
	});

	it("classifies verification commands and builds bounded deterministic proposal blocks", () => {
		for (const cmd of [
			"pytest tests/test_billing.py",
			"python3 -B -m unittest discover -v",
			"npm test",
			"npm run check",
			"npm run build:offline",
			"pnpm --filter coding-agent run test:unit",
			"node ../../node_modules/vitest/dist/cli.js --run test/suite/agent-session-agent-memory.test.ts",
			"node --test test/foo.test.ts",
			"npx tsc --noEmit",
			"cd pi-mono && npm run check",
			"cargo test --workspace",
			"go test ./...",
			"biome check src/",
			"./test.sh",
		]) {
			expect(isVerificationCommand(cmd), `expected verification: ${cmd}`).toBe(true);
		}

		for (const cmd of [
			"",
			"git status",
			"git diff src/billing/charge.py",
			'rg "test" src/',
			"cat test/a.test.ts",
			"rm -rf dist",
			'git commit -m "test"',
			"npm install",
			"python3 script.py",
			"echo pytest",
		]) {
			expect(isVerificationCommand(cmd), `expected non-verification: ${cmd}`).toBe(false);
		}

		expect(extractErrorIdentifiers("TimeoutError at line 1\nTS2339 bad prop\nSQLITE_BUSY\nTimeoutError")).toEqual([
			"TS2339",
			"SQLITE_BUSY",
			"TimeoutError",
		]);

		// Empty edited files never builds a fix proposal.
		expect(
			buildFixVerifiedProposal({
				editedFiles: [],
				errorIdentifiers: ["TimeoutError"],
				verificationCommand: "pytest",
			}),
		).toBeUndefined();

		const fixDraft = buildFixVerifiedProposal({
			editedFiles: ["/repo/src/billing/retry.py", "/repo/src/billing/index.ts"],
			failurePaths: ["/repo/src/billing/charge.py"],
			errorIdentifiers: ["TimeoutError"],
			failedCommand: "pytest tests/test_billing.py",
			verificationCommand: "pytest tests/test_billing.py",
			activeKeys: [
				"experience.billing.timeouterror",
				"billing.entry",
				"billing.retry_policy",
				"k3",
				"k4",
				"k5",
				"k6",
				"k7",
				"k8",
				"k9",
				"k10",
				"k11",
				"k12",
			],
			cwd: "/repo",
		});
		expect(fixDraft).toBeDefined();
		expect(fixDraft?.key).toBe("experience.billing.timeouterror");
		expect(fixDraft?.kind).toBe("experience");
		expect(fixDraft?.entities).toContain("src/billing/retry.py");
		expect(fixDraft?.entities).toContain("src/billing/index.ts");
		expect(fixDraft?.entities).toContain("src/billing/charge.py");
		expect(fixDraft?.entities).toContain("TimeoutError");
		expect(fixDraft?.entities).not.toContain("index.ts");
		expect(fixDraft?.contextKeys).toHaveLength(10);
		expect(fixDraft?.contextKeys).not.toContain("experience.billing.timeouterror");
		expect(fixDraft?.text).toContain("[agent-memory-proposal]");
		expect(fixDraft?.text).toContain(fixDraft?.summary ?? "");
		expect(fixDraft?.text.length).toBeLessThanOrEqual(8192);
		expect(Buffer.byteLength(JSON.stringify(fixDraft?.value), "utf8")).toBeLessThanOrEqual(2048);

		const longRun = "排".repeat(128);
		const longPath = `src/${"查".repeat(120)}/a.ts`;
		const evicted = buildEvictedFixProposal(longRun, "episode", {
			editedFiles: [longPath],
			failurePaths: [longPath],
			errorIdentifiers: ["TimeoutError"],
			moduleDir: "查".repeat(124),
			failedCommand: "测".repeat(160),
		});
		expect(evicted.value).toMatchObject({ evicted_from: longRun, trigger: "fix_unverified" });
		expect(Buffer.byteLength(JSON.stringify(evicted.value), "utf8")).toBeLessThanOrEqual(2048);

		// Trivial compaction with no edits and no unresolved errors stages nothing.
		expect(
			buildCompactionCheckpointProposal({
				modifiedFiles: [],
				unresolvedErrors: [],
				workspace: "W",
			}),
		).toBeUndefined();

		const compactDraft = buildCompactionCheckpointProposal({
			modifiedFiles: ["/repo/src/auth/tokens.ts"],
			unresolvedErrors: ["TS2339"],
			activeKeys: ["auth.token_flow"],
			workspace: "W",
			cwd: "/repo",
		});
		expect(compactDraft?.key).toBe("experience.checkpoint.auth");
		expect(compactDraft?.entities).toContain("src/auth/tokens.ts");
		expect(compactDraft?.entities).toContain("TS2339");
		expect(compactDraft?.contextKeys).toEqual(["auth.token_flow"]);
		expect(Buffer.byteLength(JSON.stringify(compactDraft?.value), "utf8")).toBeLessThanOrEqual(2048);
	});

	it("auto-stages a fix-verified proposal into /memory proposals and grows bidirectional graph edges on /memory decide", async () => {
		const { dbPath } = makeTempDb();
		let shouldFailTests = true;
		const editTool: AgentTool = {
			name: "edit",
			label: "edit",
			description: "Edit a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => {
				shouldFailTests = false;
				return {
					content: [{ type: "text", text: `edited ${(params as { path: string }).path}` }],
					details: {},
				};
			},
		};
		const bashTool: AgentTool = {
			name: "bash",
			label: "bash",
			description: "Run a shell command.",
			parameters: Type.Object({ command: Type.String() }),
			execute: async (_id, params) => {
				const command = (params as { command: string }).command;
				if (shouldFailTests) {
					throw new Error(
						`Command failed: ${command}\nFile "src/billing/charge.py", line 42\nTimeoutError: charge gateway timed out`,
					);
				}
				return {
					content: [{ type: "text", text: `PASSED: ${command}` }],
					details: {},
				};
			},
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W13",
				actor: "pi",
				token: "token-w13",
				hops: 2,
			},
			{ tools: [editTool, bashTool] },
		);

		// /memory proposals remains strictly host-only (not registered as a model tool).
		const registeredNames = managed.harness.session.getAllTools().map((tool) => tool.name);
		expect(registeredNames).not.toContain("memory_proposals");

		// Seed an active workspace memory and a private memory sharing the same file entity.
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "billing.entry",
						value: "charge() in src/billing/charge.py handles payment retries",
						source_ref: "code:billing",
						scope: "workspace",
						entities: ["src/billing/charge.py"],
					}),
					fauxToolCall("memory_remember", {
						key: "private.billing_secret",
						value: "internal personal scratchpad",
						source_ref: "user:private",
						scope: "private",
						entities: ["src/billing/charge.py"],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Seeded billing memories."),
		]);
		await managed.harness.session.prompt("Seed billing memories.");
		const remembered = managed.harness.session.messages
			.filter((message) => message.role === "toolResult" && message.toolName === "memory_remember")
			.map((message) => JSON.parse(getMessageText(message)) as RememberResult);
		const workspaceEntry = remembered[0];
		const privateEntry = remembered[1];
		if (!workspaceEntry || !privateEntry) throw new Error("expected seeded memories");

		// Run fail -> edit -> passing verification test.
		managed.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_billing.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("edit", { path: "src/billing/retry.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_billing.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("Billing timeout fixed and verified."),
		]);
		await managed.harness.session.prompt("Fix the billing timeout in src/billing/charge.py.");

		// Proposal is staged in /memory proposals and linked only to workspace memory (never private).
		const proposalsBefore = JSON.parse(await runMemoryCommand(managed, "proposals")) as ProposalsListResult;
		expect(proposalsBefore.proposals).toHaveLength(1);
		const staged = proposalsBefore.proposals[0];
		expect(staged?.status).toBe("pending");
		expect(staged?.key).toBe("experience.billing.timeouterror");
		expect(staged?.kind).toBe("experience");
		expect(staged?.source_ref).toMatch(/^pi:auto-fix:/);
		expect(staged?.entities).toContain("src/billing/retry.py");
		expect(staged?.entities).toContain("src/billing/charge.py");
		expect(staged?.entities).toContain("TimeoutError");
		expect(staged?.links).toEqual([workspaceEntry.id]);
		expect(staged?.links).not.toContain(privateEntry.id);

		// Untrusted staged proposal is NOT recalled before explicit host/user /memory decide.
		const beforeDecide = await runMemoryCommand(managed, "recall TimeoutError");
		expect(beforeDecide).not.toContain("experience.billing.timeouterror");

		// Approve proposal via host command.
		const approved = JSON.parse(await runMemoryCommand(managed, `decide ${staged?.cid} confirm`)) as DecideResult;
		expect(approved.status).toBe("active");

		const proposalsAfter = JSON.parse(await runMemoryCommand(managed, "proposals")) as ProposalsListResult;
		expect(proposalsAfter.proposals).toHaveLength(0);
		const doneProposals = JSON.parse(await runMemoryCommand(managed, "proposals done")) as ProposalsListResult;
		expect(doneProposals.proposals.map((item) => item.cid)).toEqual([staged?.cid]);

		// Verify bidirectional graph propagation between billing.entry and experience.billing.timeouterror.
		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_recall", { entities: ["src/billing/charge.py"] }),
					fauxToolCall("memory_recall", { entities: ["TimeoutError"] }),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage("Verified graph propagation."),
		]);
		await managed.harness.session.prompt("Check both directions of the updated graph.");

		const recallResults = managed.harness.session.messages
			.filter(
				(message): message is ToolResultMessage =>
					message.role === "toolResult" && message.toolName === "memory_recall",
			)
			.map((message) => message.details as unknown as RecallPacket);
		const fromExisting = recallResults[0]?.optional.map((item) => item.key) ?? [];
		const fromNew = recallResults[1]?.optional.map((item) => item.key) ?? [];
		expect(fromExisting).toContain("billing.entry");
		expect(fromExisting).toContain("experience.billing.timeouterror");
		expect(fromNew).toContain("experience.billing.timeouterror");
		expect(fromNew).toContain("billing.entry");
	});

	it("auto-stages pre-compaction checkpoint proposals without LLM calls and supports reject via forget or approve via decide", async () => {
		const { dbPath } = makeTempDb();
		const editTool: AgentTool = {
			name: "edit",
			label: "edit",
			description: "Edit a file.",
			parameters: Type.Object({ path: Type.String() }),
			execute: async (_id, params) => ({
				content: [{ type: "text", text: `edited ${(params as { path: string }).path}` }],
				details: {},
			}),
		};
		const bashTool: AgentTool = {
			name: "bash",
			label: "bash",
			description: "Run a shell command.",
			parameters: Type.Object({ command: Type.String() }),
			execute: async (_id, params) => {
				throw new Error(
					`Command failed: ${(params as { command: string }).command}\nsrc/auth/tokens.ts:18 error TS2339: Property 'exp' does not exist`,
				);
			},
		};

		const managed = await createMemorySession(
			{
				dbPath,
				workspace: "W14",
				actor: "pi",
				token: "token-w14",
				hops: 2,
			},
			{
				tools: [editTool, bashTool],
				settings: { compaction: { keepRecentTokens: 1 } },
			},
		);

		managed.harness.setResponses([
			fauxAssistantMessage(
				[
					fauxToolCall("memory_remember", {
						key: "auth.token_flow",
						value: "Refresh tokens rotate on every exchange in src/auth/tokens.ts",
						source_ref: "doc:auth",
						scope: "workspace",
						entities: ["src/auth/tokens.ts"],
					}),
				],
				{ stopReason: "toolUse" },
			),
			fauxAssistantMessage([fauxToolCall("edit", { path: "src/auth/tokens.ts" })], { stopReason: "toolUse" }),
			fauxAssistantMessage([fauxToolCall("bash", { command: "npx tsc --noEmit" })], { stopReason: "toolUse" }),
			fauxAssistantMessage("Hit TS2339 before compacting."),
		]);
		await managed.harness.session.prompt("Update token rotation in src/auth/tokens.ts.");

		const authRecord = JSON.parse(
			getMessageText(getToolResult(managed.harness, "memory_remember")),
		) as RememberResult;
		const callsBeforeCompact = managed.harness.faux.state.callCount;
		const originalStream = managed.harness.session.agent.streamFunction;
		managed.harness.session.agent.streamFunction = () => {
			throw new Error("Compaction and pre-compaction proposal extraction must not invoke any LLM");
		};

		const compactResult = await managed.harness.session.compact();
		expect(managed.harness.faux.state.callCount).toBe(callsBeforeCompact);
		expect(compactResult.summary).toContain("Deterministic Agent Memory Compaction");
		expect(compactResult.summary).toContain("src/auth/tokens.ts");

		const stagedList = JSON.parse(await runMemoryCommand(managed, "proposals")) as ProposalsListResult;
		expect(stagedList.proposals).toHaveLength(1);
		const checkpoint = stagedList.proposals[0];
		expect(checkpoint?.key).toBe("experience.checkpoint.auth");
		expect(checkpoint?.source_ref).toMatch(/^pi:auto-compact:/);
		expect(checkpoint?.entities).toContain("src/auth/tokens.ts");
		expect(checkpoint?.entities).toContain("TS2339");
		expect(checkpoint?.links).toEqual([authRecord.id]);

		// User can discard an unwanted checkpoint proposal with /memory forget.
		await runMemoryCommand(managed, `forget ${checkpoint?.cid} superseded`);
		const afterForget = JSON.parse(await runMemoryCommand(managed, "proposals")) as ProposalsListResult;
		expect(afterForget.proposals).toHaveLength(0);

		// Editing another file and compacting again produces a new checkpoint that can be approved into the graph.
		managed.harness.session.agent.streamFunction = originalStream;
		managed.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("edit", { path: "src/auth/session.ts" })], { stopReason: "toolUse" }),
			fauxAssistantMessage("Edited session file."),
		]);
		await managed.harness.session.prompt("Update src/auth/session.ts as well.");

		managed.harness.session.agent.streamFunction = () => {
			throw new Error("Second compaction must remain zero-LLM");
		};
		await managed.harness.session.compact();
		const secondList = JSON.parse(await runMemoryCommand(managed, "proposals")) as ProposalsListResult;
		expect(secondList.proposals).toHaveLength(1);
		const secondCheckpoint = secondList.proposals[0];
		expect(secondCheckpoint?.entities).toContain("src/auth/session.ts");

		const approved = JSON.parse(
			await runMemoryCommand(managed, `decide ${secondCheckpoint?.cid} confirm`),
		) as DecideResult;
		expect(approved.status).toBe("active");
		const recalled = await runMemoryCommand(managed, "recall TS2339");
		expect(recalled).toContain("experience.checkpoint.auth");
		expect(recalled).toContain("auth.token_flow");
	});

	it("enforces autoPropose guardrails (disabled option, failure without edit, and duplicate deduplication)", async () => {
		const { dbPath: dbDisabled } = makeTempDb();
		let failOnce = true;
		const makeTools = () => {
			const editTool: AgentTool = {
				name: "edit",
				label: "edit",
				description: "Edit a file.",
				parameters: Type.Object({ path: Type.String() }),
				execute: async (_id, params) => ({
					content: [{ type: "text", text: `edited ${(params as { path: string }).path}` }],
					details: {},
				}),
			};
			const bashTool: AgentTool = {
				name: "bash",
				label: "bash",
				description: "Run a shell command.",
				parameters: Type.Object({ command: Type.String() }),
				execute: async (_id, params) => {
					const command = (params as { command: string }).command;
					if (failOnce) {
						failOnce = false;
						throw new Error(`Command failed: ${command}\nsrc/worker/job.py:9 RuntimeError: boom`);
					}
					return { content: [{ type: "text", text: `PASSED: ${command}` }], details: {} };
				},
			};
			return [editTool, bashTool];
		};

		// 1. autoPropose: false suppresses both fix-verified and pre-compaction proposals.
		const disabledSession = await createMemorySession(
			{
				dbPath: dbDisabled,
				workspace: "W15A",
				actor: "pi",
				token: "token-w15a",
				autoPropose: false,
			},
			{
				tools: makeTools(),
				settings: { compaction: { keepRecentTokens: 1 } },
			},
		);
		disabledSession.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_job.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("edit", { path: "src/worker/job.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_job.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("Done."),
		]);
		await disabledSession.harness.session.prompt("Fix job worker.");
		await disabledSession.harness.session.compact();
		const disabledProposals = JSON.parse(await runMemoryCommand(disabledSession, "proposals")) as ProposalsListResult;
		expect(disabledProposals.proposals).toHaveLength(0);

		// 2. Failing verification followed directly by passing verification without an edit stages nothing,
		//    and repeating an identical fix-verified loop deduplicates to a single proposal.
		const { dbPath: dbGuard } = makeTempDb();
		failOnce = true;
		const guardedSession = await createMemorySession(
			{
				dbPath: dbGuard,
				workspace: "W15B",
				actor: "pi",
				token: "token-w15b",
			},
			{ tools: makeTools() },
		);
		guardedSession.harness.setResponses([
			fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_job.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_job.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage([fauxToolCall("edit", { path: "src/worker/unrelated.py" })], { stopReason: "toolUse" }),
			fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_job.py" })], {
				stopReason: "toolUse",
			}),
			fauxAssistantMessage("Flaky pass cleared episode."),
		]);
		await guardedSession.harness.session.prompt("Re-run flaky test.");
		const afterFlaky = JSON.parse(await runMemoryCommand(guardedSession, "proposals")) as ProposalsListResult;
		expect(afterFlaky.proposals).toHaveLength(0);

		// Trigger identical fail -> edit -> pass twice; fingerprint deduplication keeps exactly one proposal.
		for (let round = 0; round < 2; round++) {
			failOnce = true;
			guardedSession.harness.setResponses([
				fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_job.py" })], {
					stopReason: "toolUse",
				}),
				fauxAssistantMessage([fauxToolCall("edit", { path: "src/worker/job.py" })], { stopReason: "toolUse" }),
				fauxAssistantMessage([fauxToolCall("bash", { command: "pytest tests/test_job.py" })], {
					stopReason: "toolUse",
				}),
				fauxAssistantMessage(`Fixed round ${round + 1}.`),
			]);
			await guardedSession.harness.session.prompt(`Fix worker round ${round + 1}.`);
		}
		const deduped = JSON.parse(await runMemoryCommand(guardedSession, "proposals")) as ProposalsListResult;
		expect(deduped.proposals).toHaveLength(1);
		expect(deduped.proposals[0]?.key).toBe("experience.worker.runtimeerror");
	});
});
