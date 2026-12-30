/**
 * Wire types and options for the built-in `agent-memory` extension backed by the Python SQLite engine.
 */

export type MemoryScope = "workspace" | "private" | "session" | "global";
export type ConversationMemoryScope = "workspace" | "private" | "session";
export type MemoryKind = "fact" | "preference" | "experience" | "rule";
export type MemoryRelation = "topic" | "related" | "fixed";
export type MemoryRole = "reader" | "writer" | "verifier";
export type MemoryReadDetail = "body" | "summary" | "evidence";
export type MemoryFeedbackStage = "exposed" | "adopted" | "verified" | "success";
export type MemoryProcessorMode = "offline" | "none";

export interface MemoryIdentity {
	token: string;
	workspace: string;
	session: string;
	runId: string;
}

export interface MemoryPathNode {
	id: string;
	version: number;
}

export interface RecalledMemoryItem {
	id: string;
	version: number;
	key: string;
	source_ref: string;
	path: MemoryPathNode[];
	matched_by: string;
	relations: string[];
	score: number;
	tokens: number;
	value?: unknown;
	summary?: string;
}

export interface RecallPacket {
	request_id: string;
	policy_version: string;
	required: RecalledMemoryItem[];
	optional: RecalledMemoryItem[];
	status: "ok" | "insufficient_budget";
	required_tokens: number;
	budget_tokens: number;
	tokens: number;
	truncated: boolean;
	visited: string[];
}

export interface RememberResult {
	id: string;
	version: number;
	status: string;
}

export interface ReadResult {
	id: string;
	key: string;
	version: number;
	current_version: number;
	kind: MemoryKind;
	required: boolean;
	source_ref: string;
	value?: unknown;
	summary?: string;
	evidence?: Array<{ source_ref: string; span: string; actor: string }>;
}

export interface ForgetResult {
	id: string;
	status: string;
	scope: string;
}

export interface ProgressResult {
	id: string;
	status: string;
	scope: string;
}

export interface LinkResult {
	status: string;
}

export interface WorkingEntry {
	id: string;
	version: number;
	score: number;
	active: boolean;
	path: MemoryPathNode[];
	relations: string[];
	matched_by: string;
}

export interface ObserveResult {
	status: "applied" | "ignored";
	seq?: number;
	working?: WorkingEntry[];
}

export interface RunMemoryItem {
	id: string;
	key: string;
	score: number;
	summary: string;
	entities: string[];
}

export interface MemoryRun {
	run_id: string;
	seq: number;
	module_dir: string | null;
	active: RunMemoryItem[];
}

export interface RunsResult {
	runs: MemoryRun[];
}

export interface ProposalCandidate {
	cid?: string;
	status: "pending" | "merge" | "conflict" | "rejected";
	key?: string;
	kind?: MemoryKind;
	value?: unknown;
	source_ref?: string;
	evidence_span?: string;
	entities?: string[];
	links?: string[];
}

export interface ProposeResult {
	candidates: ProposalCandidate[];
}

export type StoredProposalStatus = "pending" | "merge" | "conflict" | "done";

export interface StoredProposal {
	cid: string;
	actor: string;
	key: string;
	kind: MemoryKind;
	value: unknown;
	source_ref: string;
	evidence_span: string;
	entities: string[];
	links: string[];
	base: string | null;
	version: number;
	status: StoredProposalStatus;
}

export interface ProposalsListResult {
	proposals: StoredProposal[];
}

export interface DecideResult {
	id: string;
	version: number;
	status: string;
}

export interface FeedbackResult {
	status: string;
	sample?: boolean;
}

export interface AuditResult {
	request_id: string;
	policy_version: string;
	trace: Array<Record<string, unknown>>;
	usage: Array<Record<string, unknown>>;
}

export interface PolicySample {
	rid: string;
	id: string;
	version: number;
	source: string;
	positive: number;
	path: MemoryPathNode[];
}

export interface TrainResult {
	policy_version: string;
	weight: number;
	positive: number;
	negative: number;
	samples: PolicySample[];
}

export interface ReplayCase {
	query: {
		keys?: string[];
		refs?: string[];
		entities?: string[];
		text?: string;
		budget_tokens?: number;
	};
	expected: string;
	denied?: string[];
}

export interface ReplayRow {
	top1: number;
	tokens: number;
	order: string[];
	policy_version: string;
	violations: string[];
}

export interface ReplaySideReport {
	rows: ReplayRow[];
	top1: number;
	tokens: number;
}

export interface ReplayReport {
	baseline: ReplaySideReport;
	candidate: ReplaySideReport;
	passed: boolean;
	reasons: string[];
}

export interface PolicyActivationResult {
	policy_version: string;
}

export interface BridgePingResult {
	fts: boolean;
	cap: number;
	hops: number;
	branch: number;
	visits: number;
	half_life: number;
	processor: MemoryProcessorMode;
}

export interface AgentMemoryExtensionOptions {
	/** Path to the SQLite database file. Defaults to `<agentDir>/agent-memory/memory.sqlite` or `PI_AGENT_MEMORY_DB`. */
	dbPath?: string;
	/** Directory containing the Python `memory` package (`memory/bridge.py`). Auto-discovered when omitted. */
	engineDir?: string;
	/** Python executable. Defaults to `PI_AGENT_MEMORY_PYTHON` or `"python3"`. */
	pythonCommand?: string;
	/** Workspace identifier for memory isolation. Defaults to `PI_AGENT_MEMORY_WORKSPACE` or workspace folder name. */
	workspace?: string;
	/** Actor identifier granted inside the workspace. Defaults to `PI_AGENT_MEMORY_ACTOR` or `"pi"`. */
	actor?: string;
	/** Role granted to the session actor. Defaults to `"writer"`. */
	role?: MemoryRole;
	/** Optional account identifier enabling cross-workspace `global` preferences. */
	account?: string;
	/** Explicit credential token. When omitted, a random local token is persisted alongside the database. */
	token?: string;
	/** Session identifier override. Defaults to Pi's active session id. */
	sessionId?: string;
	/** Initial task ID in an empty session. Existing sessions resume the most recent run. */
	runId?: string;
	/** Total foreground and frozen tasks (1–100). Defaults to 3. One keeps single-run module decay. */
	maxTaskSlots?: number;
	/** Share of the optional budget available to previous-task hints, capped at 0.15. Zero disables hints. */
	previousTaskBudgetRatio?: number;
	/** Maximum previous-task hints. Defaults to 2. Zero disables hints. */
	previousTaskMaxItems?: number;
	/** Default token budget passed to automatic per-turn `recall`. Defaults to 1024. */
	budgetTokens?: number;
	/** Server-side token cap configured on the Python Engine. Defaults to 4096. */
	cap?: number;
	/** Graph traversal hop limit. Defaults to 2. */
	hops?: number;
	/** Graph traversal branch limit per node. Defaults to 10. */
	branch?: number;
	/** Graph traversal total visited node limit. Defaults to 100. */
	visits?: number;
	/** Working-set decay half-life in observation steps. Defaults to 4. */
	halfLife?: number;
	/** Pluggable candidate processor mode. Defaults to `"offline"`. */
	processor?: MemoryProcessorMode;
	/** Automatically observe prompt and tool events to drive graph working-set focus. Defaults to true. */
	autoObserve?: boolean;
	/**
	 * Automatically store completed user/assistant turns as experience records so later sessions can recall them.
	 * Defaults to false unless PI_AGENT_MEMORY_RECORD_CONVERSATION is set to a truthy value.
	 */
	autoRecordConversation?: boolean;
	/** Scope for automatically recorded conversation turns. Defaults to "workspace". */
	conversationScope?: ConversationMemoryScope;
	/** Automatically recall and inject budgeted memory before every LLM call. Defaults to true. */
	autoRecall?: boolean;
	/** Automatically stage deterministic graph proposals on verified fixes and before compaction. Defaults to true. */
	autoPropose?: boolean;
	/** Replace Pi's default LLM compaction with deterministic memory-backed compaction. Defaults to true. */
	replaceCompaction?: boolean;
	/** Register model-callable `memory_*` tools. Defaults to true. */
	registerTools?: boolean;
	/** Consecutive zero-decay turns before emitting an automatic `steps=1` decay tick. Defaults to 4. */
	zeroDecayTurnLimit?: number;
	/** Consecutive file-tool calls in a new module directory needed to confirm a module switch. Defaults to 2. */
	moduleSwitchStreak?: number;
	/** Decay steps on a stable module switch in single-slot mode. Defaults to 2. */
	moduleSwitchSteps?: number;
}
