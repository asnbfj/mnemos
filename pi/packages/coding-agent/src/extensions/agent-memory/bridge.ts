/**
 * Persistent stdio JSON-line client for `python3 -B -m memory.bridge`.
 */

import { type ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { createInterface, type Interface as ReadlineInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import type { BridgePingResult, MemoryIdentity, MemoryProcessorMode, MemoryRole } from "./types.ts";

const DEFAULT_TIMEOUT_MS = 15_000;

export class AgentMemoryError extends Error {
	readonly code: string;

	constructor(code: string, message?: string) {
		super(message ?? `Agent memory error: ${code}`);
		this.name = "AgentMemoryError";
		this.code = code;
	}
}

interface PendingCall {
	resolve: (value: unknown) => void;
	reject: (error: Error) => void;
	timer: ReturnType<typeof setTimeout>;
}

interface RefableHandle {
	ref?: () => void;
	unref?: () => void;
}

export interface BridgeSpawnConfig {
	dbPath: string;
	engineDir: string;
	pythonCommand: string;
	cap: number;
	hops: number;
	branch: number;
	visits: number;
	halfLife: number;
	processor: MemoryProcessorMode;
}

/** Walk upward from `startDir` looking for a folder containing `memory/bridge.py`. */
function findEngineDirFrom(startDir: string): string | undefined {
	let current = resolve(startDir);
	for (let depth = 0; depth < 12; depth++) {
		if (existsSync(join(current, "memory", "bridge.py"))) {
			return current;
		}
		const parent = dirname(current);
		if (parent === current) break;
		current = parent;
	}
	return undefined;
}

/** Resolve the Python `memory` package root from explicit option, env var, cwd, or package tree. */
export function resolveEngineDir(cwd: string, explicitDir?: string): string | undefined {
	if (explicitDir) {
		const resolved = resolve(explicitDir);
		return existsSync(join(resolved, "memory", "bridge.py")) ? resolved : undefined;
	}
	const envDir = process.env.PI_AGENT_MEMORY_ENGINE_DIR;
	if (envDir) {
		const resolved = resolve(envDir);
		if (existsSync(join(resolved, "memory", "bridge.py"))) return resolved;
	}
	const fromCwd = findEngineDirFrom(cwd);
	if (fromCwd) return fromCwd;
	const here = dirname(fileURLToPath(import.meta.url));
	return findEngineDirFrom(here);
}

/** Derive a safe workspace identifier (<= 128 chars) from a directory path. */
export function defaultWorkspaceName(cwd: string): string {
	const raw = basename(resolve(cwd)).trim();
	const cleaned = raw.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 64);
	return cleaned.length > 0 ? cleaned : "default";
}

/** Load or create a local random bearer token for `(workspace, actor)` stored alongside `dbPath`. */
export function loadOrCreateProfileToken(dbPath: string, workspace: string, actor: string): string {
	const dir = dirname(resolve(dbPath));
	mkdirSync(dir, { recursive: true, mode: 0o700 });
	const profilePath = join(dir, "profiles.json");
	const key = `${workspace}::${actor}`;
	let store: Record<string, string> = {};
	if (existsSync(profilePath)) {
		try {
			const parsed: unknown = JSON.parse(readFileSync(profilePath, "utf8"));
			if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
				for (const [k, v] of Object.entries(parsed)) {
					if (typeof v === "string" && v.length > 0) {
						store[k] = v;
					}
				}
			}
		} catch {
			store = {};
		}
	}
	const existing = store[key];
	if (existing) return existing;
	const token = randomBytes(27).toString("base64url");
	store[key] = token;
	writeFileSync(profilePath, `${JSON.stringify(store, null, 2)}\n`, { encoding: "utf8", mode: 0o600 });
	return token;
}

export class AgentMemoryBridge {
	private readonly config: BridgeSpawnConfig;
	private proc: ChildProcessWithoutNullStreams | undefined;
	private rl: ReadlineInterface | undefined;
	private nextId = 1;
	private readonly pending = new Map<number, PendingCall>();
	private stderrTail = "";
	private closed = false;

	constructor(config: BridgeSpawnConfig) {
		this.config = config;
	}

	private ensureStarted(): ChildProcessWithoutNullStreams {
		if (this.closed) {
			throw new AgentMemoryError("closed", "Agent memory bridge is closed");
		}
		if (this.proc && this.proc.exitCode === null && !this.proc.killed) {
			return this.proc;
		}
		mkdirSync(dirname(resolve(this.config.dbPath)), { recursive: true, mode: 0o700 });
		const pythonPath = process.env.PYTHONPATH
			? `${this.config.engineDir}:${process.env.PYTHONPATH}`
			: this.config.engineDir;
		const args = [
			"-B",
			"-m",
			"memory.bridge",
			this.config.dbPath,
			"--cap",
			String(this.config.cap),
			"--hops",
			String(this.config.hops),
			"--branch",
			String(this.config.branch),
			"--visits",
			String(this.config.visits),
			"--half-life",
			String(this.config.halfLife),
			"--processor",
			this.config.processor,
		];
		const child = spawn(this.config.pythonCommand, args, {
			cwd: this.config.engineDir,
			env: { ...process.env, PYTHONPATH: pythonPath, PYTHONDONTWRITEBYTECODE: "1" },
			stdio: ["pipe", "pipe", "pipe"],
		});
		this.proc = child;
		this.stderrTail = "";

		child.stderr.on("data", (chunk: Buffer) => {
			this.stderrTail = (this.stderrTail + chunk.toString("utf8")).slice(-2000);
		});

		const rl = createInterface({ input: child.stdout, crlfDelay: Number.POSITIVE_INFINITY });
		this.rl = rl;
		rl.on("line", (line) => {
			this.handleLine(line);
		});

		child.on("error", (err) => {
			this.failAll(new AgentMemoryError("bridge_spawn_failed", err.message));
		});
		child.on("exit", (code, signal) => {
			if (this.proc === child) {
				this.proc = undefined;
			}
			const detail = this.stderrTail.trim();
			const suffix = detail ? `: ${detail}` : "";
			this.failAll(
				new AgentMemoryError(
					"bridge_exited",
					`Agent memory bridge exited (code=${String(code)}, signal=${String(signal)})${suffix}`,
				),
			);
		});

		this.syncProcessRef();
		return child;
	}

	private syncProcessRef(): void {
		const child = this.proc;
		if (!child) return;
		const keepAlive = this.pending.size > 0;
		const toggle = (handle: unknown) => {
			const refable = handle as RefableHandle | null | undefined;
			if (!refable) return;
			if (keepAlive) refable.ref?.();
			else refable.unref?.();
		};
		toggle(child);
		toggle(child.stdin);
		toggle(child.stdout);
		toggle(child.stderr);
	}

	private handleLine(line: string): void {
		const trimmed = line.trim();
		if (!trimmed) return;
		let parsed: unknown;
		try {
			parsed = JSON.parse(trimmed);
		} catch {
			return;
		}
		if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return;
		const record = parsed as Record<string, unknown>;
		const id = record.id;
		if (typeof id !== "number") return;
		const entry = this.pending.get(id);
		if (!entry) return;
		this.pending.delete(id);
		clearTimeout(entry.timer);
		this.syncProcessRef();
		if (record.ok === true) {
			entry.resolve(record.result);
			return;
		}
		const code = typeof record.error === "string" ? record.error : "unknown_error";
		entry.reject(new AgentMemoryError(code));
	}

	private failAll(error: Error): void {
		for (const [id, entry] of this.pending) {
			this.pending.delete(id);
			clearTimeout(entry.timer);
			entry.reject(error);
		}
		this.syncProcessRef();
	}

	private send<T>(action: string, params: Record<string, unknown>, timeoutMs = DEFAULT_TIMEOUT_MS): Promise<T> {
		const child = this.ensureStarted();
		const id = this.nextId++;
		return new Promise<T>((resolvePromise, rejectPromise) => {
			const timer = setTimeout(() => {
				this.pending.delete(id);
				this.syncProcessRef();
				rejectPromise(new AgentMemoryError("timeout", `Agent memory bridge timed out on ${action}`));
			}, timeoutMs);
			this.pending.set(id, {
				resolve: (value) => resolvePromise(value as T),
				reject: rejectPromise,
				timer,
			});
			this.syncProcessRef();
			const line = `${JSON.stringify({ id, action, params })}\n`;
			child.stdin.write(line, "utf8", (err) => {
				if (err) {
					const entry = this.pending.get(id);
					if (entry) {
						this.pending.delete(id);
						clearTimeout(entry.timer);
						this.syncProcessRef();
						rejectPromise(new AgentMemoryError("bridge_write_failed", err.message));
					}
				}
			});
		});
	}

	ping(): Promise<BridgePingResult> {
		return this.send<BridgePingResult>("ping", {});
	}

	grant(
		token: string,
		workspace: string,
		actor: string,
		role: MemoryRole = "writer",
		account?: string,
	): Promise<{ status: string }> {
		return this.send<{ status: string }>("grant", {
			token,
			workspace,
			actor,
			role,
			...(account !== undefined ? { account } : {}),
		});
	}

	revoke(token: string, workspace: string): Promise<{ status: string }> {
		return this.send<{ status: string }>("revoke", { token, workspace });
	}

	drain(limit = 1000, newest = false): Promise<{ count: number }> {
		return this.send<{ count: number }>("drain", { limit, newest });
	}

	rebuild(): Promise<{ status: string }> {
		return this.send<{ status: string }>("rebuild", {});
	}

	setProcessor(mode: MemoryProcessorMode): Promise<{ processor: MemoryProcessorMode }> {
		return this.send<{ processor: MemoryProcessorMode }>("set_processor", { mode });
	}

	call<T>(op: string, identity: MemoryIdentity, payload: Record<string, unknown> = {}): Promise<T> {
		return this.send<T>("call", {
			op,
			token: identity.token,
			workspace: identity.workspace,
			session: identity.session,
			run_id: identity.runId,
			payload,
		});
	}

	async close(): Promise<void> {
		this.closed = true;
		this.rl?.close();
		this.rl = undefined;
		const child = this.proc;
		this.proc = undefined;
		this.failAll(new AgentMemoryError("closed", "Agent memory bridge closed"));
		if (!child || child.exitCode !== null) return;
		await new Promise<void>((resolveClose) => {
			const killTimer = setTimeout(() => {
				if (child.exitCode === null) {
					child.kill("SIGKILL");
				}
				resolveClose();
			}, 1500);
			child.once("exit", () => {
				clearTimeout(killTimer);
				resolveClose();
			});
			child.stdin.end();
		});
	}
}
