/**
 * Conversation-memory records shared by automatic Pi capture and benchmark history importers.
 */

import { createHash } from "node:crypto";
import type { AgentMemoryBridge } from "./bridge.ts";
import { extractConversationTerms } from "./signals.ts";
import type { ConversationMemoryScope, LinkResult, MemoryIdentity, RememberResult } from "./types.ts";

const VALUE_SAFE_BYTES = 7600;
const TARGET_CHUNK_BYTES = 1200;
const MAX_TERMS = 64;
const MAX_ENTITIES = 32;

export type ConversationRole = "user" | "assistant";

export interface ConversationTurn {
	role: ConversationRole;
	text: string;
	/** Unix milliseconds. Defaults to the current time. */
	timestamp?: number;
	/** Optional human-readable timestamp or session date stored in value metadata without polluting entity terms. */
	date?: string;
	/** Conversation/session identifier retained in the record. Defaults to "default". */
	sessionId?: string;
	/** Optional stable source reference. A part suffix is appended for chunked turns. */
	sourceRef?: string;
}

export interface ConversationMemoryValue {
	type: "conversation";
	role: ConversationRole;
	text: string;
	timestamp: number;
	date?: string;
	session_id: string;
	part: number;
	parts: number;
}

export interface ConversationMemoryRecord {
	key: string;
	sourceRef: string;
	idempotencyKey: string;
	value: ConversationMemoryValue;
	entities: string[];
	aliases: string[];
}

function truncateToBytes(text: string, maxBytes: number): [string, string] {
	let low = 1;
	let high = text.length;
	let best = 0;
	while (low <= high) {
		const middle = Math.floor((low + high) / 2);
		if (Buffer.byteLength(text.slice(0, middle), "utf8") <= maxBytes) {
			best = middle;
			low = middle + 1;
		} else {
			high = middle - 1;
		}
	}
	let cut = best;
	if (cut > 0 && cut < text.length) {
		const last = text.charCodeAt(cut - 1);
		if (last >= 0xd800 && last <= 0xdbff) cut -= 1;
	}
	if (cut <= 0) return ["", text];
	if (cut < text.length) {
		const minBreak = Math.floor(cut * 0.6);
		const window = text.slice(minBreak, cut);
		for (const sep of ["\n\n", "\n", ". ", "? ", "! ", " "]) {
			const pos = window.lastIndexOf(sep);
			if (pos >= 0) {
				const candidate = minBreak + pos + sep.length;
				if (candidate > 0 && candidate <= cut) {
					cut = candidate;
					break;
				}
			}
		}
	}
	return [text.slice(0, cut), text.slice(cut)];
}

function splitTextByBytes(text: string, maxBytes: number): string[] {
	const chunks: string[] = [];
	let remaining = text;
	while (Buffer.byteLength(remaining, "utf8") > maxBytes) {
		const [head, tail] = truncateToBytes(remaining, maxBytes);
		if (head.length === 0) break;
		chunks.push(head);
		remaining = tail;
	}
	if (remaining.length > 0) chunks.push(remaining);
	return chunks;
}

function digestTurn(
	turn: ConversationTurn,
	sessionId: string,
	timestamp: number,
	text: string,
	sourceRef: string,
): string {
	const hash = createHash("sha256");
	for (const part of [sessionId, String(timestamp), turn.role, text, sourceRef]) {
		hash.update(part);
		hash.update("\0");
	}
	return hash.digest("hex");
}

function buildValue(
	role: ConversationRole,
	text: string,
	timestamp: number,
	date: string | undefined,
	sessionId: string,
	part: number,
	parts: number,
): ConversationMemoryValue {
	return {
		type: "conversation",
		role,
		text,
		timestamp,
		...(date ? { date } : {}),
		session_id: sessionId,
		part,
		parts,
	};
}

function valueFits(value: ConversationMemoryValue): boolean {
	return Buffer.byteLength(JSON.stringify(value), "utf8") <= VALUE_SAFE_BYTES;
}

function fitChunks(
	text: string,
	role: ConversationRole,
	timestamp: number,
	date: string | undefined,
	sessionId: string,
): string[] {
	let chunks = splitTextByBytes(text, TARGET_CHUNK_BYTES);
	for (;;) {
		let split = false;
		const next: string[] = [];
		for (let index = 0; index < chunks.length; index++) {
			const chunk = chunks[index] ?? "";
			if (valueFits(buildValue(role, chunk, timestamp, date, sessionId, index + 1, chunks.length))) {
				next.push(chunk);
				continue;
			}
			const halfBytes = Math.max(1, Math.floor(Buffer.byteLength(chunk, "utf8") / 2));
			const pieces = splitTextByBytes(chunk, halfBytes);
			if (pieces.length <= 1) {
				next.push(chunk);
				continue;
			}
			next.push(...pieces);
			split = true;
		}
		chunks = next;
		if (!split) return chunks;
	}
}

/** Build bounded, deterministic memory records for one conversation turn. */
export function buildConversationMemoryRecords(turn: ConversationTurn): ConversationMemoryRecord[] {
	const text = turn.text.trim();
	if (text.length === 0) return [];

	const timestamp =
		turn.timestamp !== undefined && Number.isFinite(turn.timestamp) ? Math.trunc(turn.timestamp) : Date.now();
	const trimmedDate = turn.date?.trim();
	const date = trimmedDate ? trimmedDate.slice(0, 64) : undefined;
	const sessionId = (turn.sessionId?.trim() || "default").slice(0, 128);
	const explicitSource = turn.sourceRef?.trim();
	const digest = digestTurn(turn, sessionId, timestamp, text, explicitSource ?? "");
	const baseSource = explicitSource
		? Array.from(explicitSource).slice(0, 108).join("")
		: `pi:conversation:${digest.slice(0, 32)}`;
	const chunks = fitChunks(text, turn.role, timestamp, date, sessionId);

	return chunks.map((chunk, index) => {
		const terms = extractConversationTerms(chunk, MAX_TERMS);
		return {
			key: `conversation.${turn.role}.${digest.slice(0, 24)}.p${index + 1}`,
			sourceRef: `${baseSource}:p${index + 1}`,
			idempotencyKey: `pi:conversation:${digest.slice(0, 32)}:${index + 1}`,
			value: buildValue(turn.role, chunk, timestamp, date, sessionId, index + 1, chunks.length),
			entities: terms.slice(0, MAX_ENTITIES),
			aliases: terms.slice(MAX_ENTITIES),
		};
	});
}

/**
 * Persist arbitrary conversation history using the same chunking and indexing rules as live Pi capture.
 * Ingestion never reads benchmark labels or calls an LLM.
 */
export async function recordConversationHistory(
	bridge: AgentMemoryBridge,
	identity: MemoryIdentity,
	turns: readonly ConversationTurn[],
	options: { scope?: ConversationMemoryScope } = {},
): Promise<number> {
	const scope = options.scope ?? "workspace";
	if (scope !== "workspace" && scope !== "private" && scope !== "session") {
		throw new RangeError("conversation scope must be workspace, private, or session");
	}

	let recorded = 0;
	let previousSessionId: string | undefined;
	let previousRole: ConversationRole | undefined;
	let previousTurnPartIds: string[] = [];
	for (const turn of turns) {
		const records = buildConversationMemoryRecords(turn);
		if (records.length === 0) continue;
		const sessionId = records[0]?.value.session_id;
		const currentPartIds: string[] = [];
		for (const record of records) {
			const created = await bridge.call<RememberResult>("remember", identity, {
				key: record.key,
				value: record.value,
				source_ref: record.sourceRef,
				idempotency_key: record.idempotencyKey,
				scope,
				kind: "experience",
				required: false,
				entities: record.entities,
				aliases: record.aliases,
			});
			if (!currentPartIds.includes(created.id)) {
				currentPartIds.push(created.id);
			}
			recorded += 1;
		}
		const firstPartId = currentPartIds[0];
		if (
			firstPartId &&
			previousTurnPartIds.length > 0 &&
			previousSessionId === sessionId &&
			(turn.role === "user" || previousRole === "user")
		) {
			// Keep 1-hop user fact partner at 0.85 (>=80 full render for top seeds, below >=86 secondary direct seeds) and 2-hop <70.
			if (turn.role === "user") {
				for (const assistantPartId of previousTurnPartIds) {
					if (assistantPartId === firstPartId) continue;
					await bridge.call<LinkResult>("link", identity, {
						src: assistantPartId,
						dst: firstPartId,
						relation: "fixed",
						weight: 0.85,
					});
				}
				const prevAnchor = previousTurnPartIds[previousTurnPartIds.length - 1];
				if (prevAnchor && prevAnchor !== firstPartId) {
					await bridge.call<LinkResult>("link", identity, {
						src: firstPartId,
						dst: prevAnchor,
						relation: "fixed",
						weight: 0.82,
					});
				}
			} else {
				const userAnchor = previousTurnPartIds[0];
				if (userAnchor) {
					for (const assistantPartId of currentPartIds) {
						if (assistantPartId === userAnchor) continue;
						await bridge.call<LinkResult>("link", identity, {
							src: assistantPartId,
							dst: userAnchor,
							relation: "fixed",
							weight: 0.85,
						});
					}
					if (userAnchor !== firstPartId) {
						await bridge.call<LinkResult>("link", identity, {
							src: userAnchor,
							dst: firstPartId,
							relation: "fixed",
							weight: 0.82,
						});
					}
				}
			}
		}
		previousSessionId = sessionId;
		previousRole = turn.role;
		previousTurnPartIds = currentPartIds;
	}
	return recorded;
}
