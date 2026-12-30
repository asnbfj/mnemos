/**
 * Model-callable tools for the built-in `agent-memory` extension.
 *
 * Approval (`decide`), policy training/activation/rollback (`train`, `replay`, `activate`, `rollback`),
 * and credential administration (`grant`, `revoke`) remain host/user-only via `/memory`.
 */

import { randomUUID } from "node:crypto";
import { type Static, Type } from "typebox";
import type { ExtensionContext, ToolDefinition } from "../../core/extensions/types.ts";
import { formatRecallContext } from "./signals.ts";
import type {
	FeedbackResult,
	ForgetResult,
	LinkResult,
	ObserveResult,
	ProgressResult,
	ProposeResult,
	ReadResult,
	RecallPacket,
	RememberResult,
} from "./types.ts";

export interface AgentMemoryToolRuntime {
	call<T>(ctx: ExtensionContext, op: string, payload?: Record<string, unknown>): Promise<T>;
	nextSeq(explicitSeq?: number): number;
	getDefaultBudgetTokens(): number;
	rememberLastRecall(packet: RecallPacket): void;
	getLastRecallRequestId(): string | undefined;
}

const memoryValueSchema = Type.Union(
	[
		Type.String(),
		Type.Number(),
		Type.Boolean(),
		Type.Array(Type.Unknown()),
		Type.Record(Type.String(), Type.Unknown()),
	],
	{
		description: "JSON value to store (string, number, boolean, array, or object; must not be null).",
	},
);

const memoryKindSchema = Type.Union([
	Type.Literal("fact"),
	Type.Literal("preference"),
	Type.Literal("experience"),
	Type.Literal("rule"),
]);

const memoryRelationSchema = Type.Union([Type.Literal("related"), Type.Literal("topic"), Type.Literal("fixed")]);

const memoryRecallSchema = Type.Object({
	budget_tokens: Type.Optional(
		Type.Number({ minimum: 0, description: "Maximum token budget for the recalled memory packet." }),
	),
	keys: Type.Optional(Type.Array(Type.String(), { description: "Exact memory keys to look up." })),
	refs: Type.Optional(Type.Array(Type.String(), { description: "Explicit 32-hex memory IDs to look up." })),
	entities: Type.Optional(Type.Array(Type.String(), { description: "Entity or alias terms to match." })),
	text: Type.Optional(Type.String({ description: "Short literal phrase to match against indexed terms." })),
});

const memoryReadSchema = Type.Object({
	id: Type.String({ description: "Memory ID to inspect." }),
	version: Type.Optional(Type.Number({ minimum: 1, description: "Specific historical version number to read." })),
	detail: Type.Optional(
		Type.Union([Type.Literal("body"), Type.Literal("summary"), Type.Literal("evidence")], {
			description: "Level of detail to read. Defaults to body.",
		}),
	),
});

const memoryRememberSchema = Type.Object({
	key: Type.String({ description: "Stable dot-delimited memory key, e.g. 'project.build_cmd'." }),
	value: memoryValueSchema,
	source_ref: Type.String({ description: "Provenance reference describing where this fact came from." }),
	idempotency_key: Type.Optional(
		Type.String({ description: "Optional idempotency key to make retries safe and deduplicated." }),
	),
	scope: Type.Optional(
		Type.Union(
			[Type.Literal("private"), Type.Literal("workspace"), Type.Literal("session"), Type.Literal("global")],
			{
				description:
					"Isolation scope. Defaults to 'private' for safety; use 'workspace' for shared project memory.",
			},
		),
	),
	kind: Type.Optional(memoryKindSchema),
	required: Type.Optional(
		Type.Boolean({ description: "Pin this entry as a required constraint always included in recalls." }),
	),
	entities: Type.Optional(
		Type.Array(Type.String(), { description: "Entity terms indexed for deterministic lookup." }),
	),
	aliases: Type.Optional(Type.Array(Type.String(), { description: "Alias terms indexed for deterministic lookup." })),
	expires: Type.Optional(
		Type.Number({ description: "Optional Unix timestamp (seconds) after which this entry expires." }),
	),
});

const memoryReviseSchema = Type.Object({
	id: Type.String({ description: "Memory ID to update." }),
	expected_version: Type.Number({
		minimum: 1,
		description: "Current version expected by optimistic concurrency control.",
	}),
	value: memoryValueSchema,
	source_ref: Type.String({ description: "Provenance reference for this revision." }),
	idempotency_key: Type.Optional(Type.String({ description: "Optional idempotency key for safe retries." })),
	expires: Type.Optional(Type.Number({ description: "Optional replacement Unix expiry timestamp (seconds)." })),
});

const memoryForgetSchema = Type.Object({
	id: Type.String({ description: "Memory ID or pending proposal ID to withdraw." }),
	reason: Type.String({ description: "Reason for withdrawing the memory." }),
	idempotency_key: Type.Optional(Type.String({ description: "Optional idempotency key for safe retries." })),
	scope: Type.Optional(Type.Literal("all_versions", { description: "Withdrawal scope. Defaults to all_versions." })),
});

const memoryProgressSchema = Type.Object({
	id: Type.String({ description: "Memory ID or proposal ID whose withdrawal progress should be checked." }),
});

const memoryObserveSchema = Type.Object({
	entities: Type.Optional(Type.Array(Type.String(), { description: "Entity signals observed in the current task." })),
	refs: Type.Optional(Type.Array(Type.String(), { description: "Memory IDs explicitly referenced." })),
	strength: Type.Optional(Type.Number({ minimum: 0, maximum: 100, description: "Signal strength (0-100)." })),
	steps: Type.Optional(
		Type.Number({
			minimum: 0,
			description: "Decay step count to advance the working set (0 activates without decaying). Defaults to 1.",
		}),
	),
	event_id: Type.Optional(Type.String({ description: "Optional unique observation event ID." })),
	seq: Type.Optional(Type.Number({ minimum: 1, description: "Optional strictly increasing sequence number." })),
});

const memoryFeedbackSchema = Type.Object({
	request_id: Type.Optional(
		Type.String({ description: "Recall request_id to attribute feedback to. Defaults to the latest recall." }),
	),
	stage: Type.Union(
		[Type.Literal("exposed"), Type.Literal("adopted"), Type.Literal("verified"), Type.Literal("success")],
		{ description: "Usage lifecycle stage." },
	),
	id: Type.Optional(Type.String({ description: "Recalled memory ID." })),
	version: Type.Optional(Type.Number({ minimum: 1, description: "Recalled memory version." })),
	evidence_ref: Type.Optional(Type.String({ description: "Evidence reference tying usage to a concrete artifact." })),
	result: Type.Optional(
		Type.Union([Type.Literal("positive"), Type.Literal("negative")], {
			description: "Outcome attribution for adopted/verified stages.",
		}),
	),
	artifact_version: Type.Optional(
		Type.String({ description: "Artifact version identifier required for the verified stage." }),
	),
	check_result: Type.Optional(
		Type.Union([Type.Literal("pass"), Type.Literal("fail")], {
			description: "Verification outcome required for the verified stage.",
		}),
	),
});

const memoryLinkSchema = Type.Object({
	src: Type.String({ description: "Source memory ID." }),
	dst: Type.String({ description: "Destination memory ID." }),
	relation: Type.Optional(memoryRelationSchema),
	weight: Type.Optional(Type.Number({ minimum: 0, maximum: 1, description: "Edge weight (0-1). Defaults to 0.9." })),
});

const memoryProposeSchema = Type.Object({
	text: Type.String({ description: "Untrusted text to extract candidate workspace proposals from." }),
	source_ref: Type.String({ description: "Source reference for the untrusted text." }),
	context_keys: Type.Optional(
		Type.Array(Type.String(), { description: "Optional existing workspace keys to pass as processor context." }),
	),
});

export type MemoryRecallInput = Static<typeof memoryRecallSchema>;
export type MemoryReadInput = Static<typeof memoryReadSchema>;
export type MemoryRememberInput = Static<typeof memoryRememberSchema>;
export type MemoryReviseInput = Static<typeof memoryReviseSchema>;
export type MemoryForgetInput = Static<typeof memoryForgetSchema>;
export type MemoryProgressInput = Static<typeof memoryProgressSchema>;
export type MemoryObserveInput = Static<typeof memoryObserveSchema>;
export type MemoryFeedbackInput = Static<typeof memoryFeedbackSchema>;
export type MemoryLinkInput = Static<typeof memoryLinkSchema>;
export type MemoryProposeInput = Static<typeof memoryProposeSchema>;

export const MEMORY_TOOL_NAMES = [
	"memory_recall",
	"memory_read",
	"memory_remember",
	"memory_revise",
	"memory_forget",
	"memory_progress",
	"memory_observe",
	"memory_feedback",
	"memory_link",
	"memory_propose",
] as const;

function jsonResult<T>(data: T, summary?: string) {
	const text = summary ? `${summary}\n${JSON.stringify(data, null, 2)}` : JSON.stringify(data, null, 2);
	return {
		content: [{ type: "text" as const, text }],
		details: data,
	};
}

export function createAgentMemoryTools(runtime: AgentMemoryToolRuntime): ToolDefinition[] {
	const recallTool: ToolDefinition<typeof memoryRecallSchema, RecallPacket> = {
		name: "memory_recall",
		label: "memory_recall",
		description:
			"Deterministically recall budgeted long-term and working-set memories by exact key, memory ID ref, entity/alias, or short literal text.",
		promptSnippet: "Recall budgeted long-term and active working-set memories",
		parameters: memoryRecallSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload: Record<string, unknown> = {
				budget_tokens: params.budget_tokens ?? runtime.getDefaultBudgetTokens(),
			};
			if (params.keys && params.keys.length > 0) payload.keys = params.keys;
			if (params.refs && params.refs.length > 0) payload.refs = params.refs;
			if (params.entities && params.entities.length > 0) payload.entities = params.entities;
			if (params.text !== undefined) payload.text = params.text;
			const packet = await runtime.call<RecallPacket>(ctx, "recall", payload);
			runtime.rememberLastRecall(packet);
			const rendered = formatRecallContext(packet);
			return jsonResult(packet, rendered);
		},
	};

	const readTool: ToolDefinition<typeof memoryReadSchema, ReadResult> = {
		name: "memory_read",
		label: "memory_read",
		description:
			"Read a specific memory record by ID, including historical versions, summary, or provenance evidence.",
		promptSnippet: "Read a memory record body, summary, or evidence by ID",
		parameters: memoryReadSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload: Record<string, unknown> = {
				id: params.id,
				detail: params.detail ?? "body",
			};
			if (params.version !== undefined) payload.version = params.version;
			const result = await runtime.call<ReadResult>(ctx, "read", payload);
			return jsonResult(result);
		},
	};

	const rememberTool: ToolDefinition<typeof memoryRememberSchema, RememberResult> = {
		name: "memory_remember",
		label: "memory_remember",
		description:
			"Store a new structured memory entry in SQLite with provenance, scope isolation, and optional entities/aliases. Defaults to scope='private'.",
		promptSnippet: "Store a new structured memory record",
		parameters: memoryRememberSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload: Record<string, unknown> = {
				key: params.key,
				value: params.value,
				source_ref: params.source_ref,
				idempotency_key: params.idempotency_key ?? randomUUID(),
				scope: params.scope ?? "private",
				kind: params.kind ?? "fact",
			};
			if (params.required !== undefined) payload.required = params.required;
			if (params.entities !== undefined) payload.entities = params.entities;
			if (params.aliases !== undefined) payload.aliases = params.aliases;
			if (params.expires !== undefined) payload.expires = params.expires;
			const result = await runtime.call<RememberResult>(ctx, "remember", payload);
			return jsonResult(result);
		},
	};

	const reviseTool: ToolDefinition<typeof memoryReviseSchema, RememberResult> = {
		name: "memory_revise",
		label: "memory_revise",
		description:
			"Update an existing memory record using optimistic concurrency control (expected_version). Fails with conflict on version mismatch.",
		promptSnippet: "Revise an existing memory record with optimistic version checking",
		parameters: memoryReviseSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload: Record<string, unknown> = {
				id: params.id,
				expected_version: params.expected_version,
				value: params.value,
				source_ref: params.source_ref,
				idempotency_key: params.idempotency_key ?? randomUUID(),
			};
			if (params.expires !== undefined) payload.expires = params.expires;
			const result = await runtime.call<RememberResult>(ctx, "revise", payload);
			return jsonResult(result);
		},
	};

	const forgetTool: ToolDefinition<typeof memoryForgetSchema, ForgetResult> = {
		name: "memory_forget",
		label: "memory_forget",
		description: "Withdraw a memory record across all versions or remove a pending proposal.",
		promptSnippet: "Withdraw a memory record or pending proposal",
		parameters: memoryForgetSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const result = await runtime.call<ForgetResult>(ctx, "forget", {
				id: params.id,
				reason: params.reason,
				idempotency_key: params.idempotency_key ?? randomUUID(),
				scope: params.scope ?? "all_versions",
			});
			return jsonResult(result);
		},
	};

	const progressTool: ToolDefinition<typeof memoryProgressSchema, ProgressResult> = {
		name: "memory_progress",
		label: "memory_progress",
		description: "Check asynchronous purge progress for a withdrawn memory record.",
		promptSnippet: "Check withdrawal purge progress",
		parameters: memoryProgressSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const result = await runtime.call<ProgressResult>(ctx, "progress", { id: params.id });
			return jsonResult(result);
		},
	};

	const observeTool: ToolDefinition<typeof memoryObserveSchema, ObserveResult> = {
		name: "memory_observe",
		label: "memory_observe",
		description:
			"Emit a deterministic observation event to propagate graph focus and advance half-life working-set decay.",
		promptSnippet: "Observe task signals to focus graph working set and advance decay",
		parameters: memoryObserveSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload: Record<string, unknown> = {
				event_id: params.event_id ?? randomUUID(),
				entities: params.entities ?? [],
				refs: params.refs ?? [],
				strength: params.strength ?? 100,
				steps: params.steps ?? 1,
			};
			if (params.seq !== undefined) {
				payload.seq = params.seq;
			}
			const result = await runtime.call<ObserveResult>(ctx, "observe", payload);
			return jsonResult(result);
		},
	};

	const feedbackTool: ToolDefinition<typeof memoryFeedbackSchema, FeedbackResult> = {
		name: "memory_feedback",
		label: "memory_feedback",
		description:
			"Record memory usage feedback (exposed, adopted, verified) tied to a recall request_id and record version.",
		promptSnippet: "Record usage feedback for recalled memories",
		parameters: memoryFeedbackSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const requestId = params.request_id ?? runtime.getLastRecallRequestId();
			if (!requestId) {
				throw new Error("request_id is required because no recall packet has been recorded yet");
			}
			const payload: Record<string, unknown> = {
				request_id: requestId,
				stage: params.stage,
			};
			if (params.id !== undefined) payload.id = params.id;
			if (params.version !== undefined) payload.version = params.version;
			if (params.evidence_ref !== undefined) payload.evidence_ref = params.evidence_ref;
			if (params.result !== undefined) payload.result = params.result;
			if (params.artifact_version !== undefined) payload.artifact_version = params.artifact_version;
			if (params.check_result !== undefined) payload.check_result = params.check_result;
			const result = await runtime.call<FeedbackResult>(ctx, "feedback", payload);
			return jsonResult(result);
		},
	};

	const linkTool: ToolDefinition<typeof memoryLinkSchema, LinkResult> = {
		name: "memory_link",
		label: "memory_link",
		description:
			"Create a directed graph edge (related, topic, or fixed) between two memory IDs for bounded graph focus propagation.",
		promptSnippet: "Link two memory records in the focus graph",
		parameters: memoryLinkSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const result = await runtime.call<LinkResult>(ctx, "link", {
				src: params.src,
				dst: params.dst,
				relation: params.relation ?? "related",
				weight: params.weight ?? 0.9,
			});
			return jsonResult(result);
		},
	};

	const proposeTool: ToolDefinition<typeof memoryProposeSchema, ProposeResult> = {
		name: "memory_propose",
		label: "memory_propose",
		description:
			"Stage untrusted candidate workspace proposals via the configured processor. Proposals never become authoritative until approved via /memory decide.",
		promptSnippet: "Stage untrusted candidate memory proposals for user review",
		parameters: memoryProposeSchema,
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload: Record<string, unknown> = {
				text: params.text,
				source_ref: params.source_ref,
			};
			if (params.context_keys && params.context_keys.length > 0) {
				payload.context_keys = params.context_keys;
			}
			const result = await runtime.call<ProposeResult>(ctx, "propose", payload);
			return jsonResult(result);
		},
	};

	return [
		recallTool as ToolDefinition,
		readTool as ToolDefinition,
		rememberTool as ToolDefinition,
		reviseTool as ToolDefinition,
		forgetTool as ToolDefinition,
		progressTool as ToolDefinition,
		observeTool as ToolDefinition,
		feedbackTool as ToolDefinition,
		linkTool as ToolDefinition,
		proposeTool as ToolDefinition,
	];
}
