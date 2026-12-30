import { mkdir, readFile, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import {
  getDesktopState,
  launchDesktop,
  makeUserDataDir,
  makeWorkspace,
  seedAgentDir,
  waitForWorkspaceByPath,
  writeProjectExtension,
} from "../helpers/electron-app";

const PROVIDER_ID = "memory-gui-test";
const MODEL_ID = "scripted";

const scriptedProviderSource = String.raw`
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";

function extractMessageText(message) {
  if (!message) return "";
  if (typeof message.content === "string") return message.content;
  if (Array.isArray(message.content)) {
    return message.content
      .filter((part) => part && part.type === "text")
      .map((part) => part.text)
      .join("\n");
  }
  return "";
}

export default function scriptedMemoryProvider(pi) {
  pi.registerProvider("${PROVIDER_ID}", {
    baseUrl: "http://127.0.0.1:9/never-contact",
    apiKey: "LOCAL_TEST_CANARY",
    api: "${PROVIDER_ID}",
    models: [{
      id: "${MODEL_ID}",
      name: "Scripted memory verifier",
      reasoning: false,
      input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 200000,
      maxTokens: 4096,
    }],
    streamSimple(model, context) {
      const lastUserIndex = context.messages.findLastIndex((message) => message.role === "user");
      const userPrompt = extractMessageText(context.messages[lastUserIndex]);
      const assistantTurns = context.messages
        .slice(lastUserIndex + 1)
        .filter((message) => message.role === "assistant").length;
      const memoryToolCount = pi.getActiveTools().filter(
        (name) => typeof name === "string" && name.startsWith("memory_"),
      ).length;

      let content;
      if (userPrompt.startsWith("Seed and explore")) {
        if (assistantTurns === 0) {
          content = [
            {
              type: "toolCall",
              id: "remember-" + lastUserIndex,
              name: "memory_remember",
              arguments: {
                key: "billing.entry",
                kind: "fact",
                scope: "workspace",
                value: "Charge entry lives in src/billing/charge.ts",
                source_ref: "code:billing",
                entities: ["charge_pipeline"],
              },
            },
            {
              type: "toolCall",
              id: "observe-" + lastUserIndex,
              name: "memory_observe",
              arguments: {
                entities: ["charge_pipeline"],
                strength: 100,
                steps: 0,
              },
            },
          ];
        } else if (assistantTurns === 1) {
          content = [
            {
              type: "toolCall",
              id: "read-charge-" + lastUserIndex,
              name: "read",
              arguments: { path: "src/billing/charge.ts" },
            },
            {
              type: "toolCall",
              id: "read-retry-" + lastUserIndex,
              name: "read",
              arguments: { path: "src/billing/retry.ts" },
            },
          ];
        } else if (assistantTurns === 2) {
          content = [
            {
              type: "toolCall",
              id: "grep-billing-" + lastUserIndex,
              name: "bash",
              arguments: { command: "grep -R MAX_RETRIES src/billing" },
            },
          ];
        } else {
          content = [
            {
              type: "text",
              text: "Seeded and explored (memoryTools=" + memoryToolCount + ")",
            },
          ];
        }
      } else if (userPrompt.startsWith("Edit and test")) {
        if (assistantTurns === 0) {
          content = [
            {
              type: "toolCall",
              id: "edit-charge-" + lastUserIndex,
              name: "edit",
              arguments: {
                path: "src/billing/charge.ts",
                oldText: "return 'v1';",
                newText: "return 'v2';",
              },
            },
            {
              type: "toolCall",
              id: "bash-test-" + lastUserIndex,
              name: "bash",
              arguments: { command: "npm test" },
            },
          ];
        } else {
          content = [
            {
              type: "text",
              text: "Edited and tested (memoryTools=" + memoryToolCount + ")",
            },
          ];
        }
      } else {
        content = [
          {
            type: "text",
            text: "Tools checked (memoryTools=" + memoryToolCount + ")",
          },
        ];
      }

      const hasToolCalls = content.some((part) => part.type === "toolCall");
      const message = {
        role: "assistant",
        content,
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: {
          input: 1000,
          output: 80,
          cacheRead: 0,
          cacheWrite: 0,
          totalTokens: 1080,
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
        },
        stopReason: hasToolCalls ? "toolUse" : "stop",
        timestamp: Date.now(),
      };
      const stream = createAssistantMessageEventStream();
      void (async () => {
        stream.push({ type: "start", partial: { ...message, content: [] } });
        if (!hasToolCalls && content[0]?.type === "text") {
          stream.push({
            type: "text_delta",
            contentIndex: 0,
            delta: content[0].text,
            partial: message,
          });
        }
        stream.push({ type: "done", reason: message.stopReason, message });
      })();
      return stream;
    },
  });
}
`;

async function activeSessionKey(window: Page): Promise<string> {
  const state = await getDesktopState(window);
  return `${state.selectedWorkspaceId}:${state.selectedSessionId}`;
}

async function runSlashCommandForNotice(window: Page, command: string): Promise<string> {
  const sessionKey = await activeSessionKey(window);
  const beforeState = await getDesktopState(window);
  const seenIds = new Set(
    beforeState.sessionExtensionUiBySession[sessionKey]?.notices.map((notice) => notice.id) ?? [],
  );

  const composer = window.getByTestId("composer");
  await composer.fill(command);
  await composer.press("Enter");

  let latestMessage = "";
  await expect
    .poll(
      async () => {
        const nextState = await getDesktopState(window);
        const notices = nextState.sessionExtensionUiBySession[sessionKey]?.notices ?? [];
        const fresh = notices.find((notice) => !seenIds.has(notice.id));
        if (!fresh) {
          return false;
        }
        latestMessage = fresh.message;
        return true;
      },
      { timeout: 15_000 },
    )
    .toBe(true);

  await expect(window.getByTestId("extension-notices")).toContainText(
    latestMessage.split("\n")[0] ?? "",
  );
  return latestMessage;
}

test("defaults PI_AGENT_MEMORY_DB to the shared .pi-memory database when unset on launch", async () => {
  test.setTimeout(60_000);
  const userDataDir = await makeUserDataDir();
  const workspacePath = await makeWorkspace("memory-default-db-workspace");
  const harness = await launchDesktop(userDataDir, {
    initialWorkspaces: [workspacePath],
    envOverrides: { PI_AGENT_MEMORY_DB: undefined },
    testMode: "background",
  });
  try {
    await harness.firstWindow();
    const resolvedDbPath = await harness.electronApp.evaluate(
      () => process.env.PI_AGENT_MEMORY_DB ?? "",
    );
    expect(resolvedDbPath).toBe(
      join(homedir(), "Downloads", "Codex", "agent_memery", ".pi-memory", "memory.sqlite"),
    );
  } finally {
    await harness.close();
  }
});

test("supports /memory commands, 3-slot task switching, read-only zero decay, single-turn decay cap, and Settings add-on toggling", async () => {
  test.setTimeout(120_000);
  const userDataDir = await makeUserDataDir();
  const agentDir = join(userDataDir, "agent");
  const workspacePath = await makeWorkspace("memory-gui-project");
  const dbPath = join(userDataDir, "agent-memory", "memory.sqlite");
  const artifactDir = process.env.PI_CAPTURE_MEMORY_ARTIFACTS?.trim();

  await mkdir(join(workspacePath, "src", "billing"), { recursive: true });
  await writeFile(
    join(workspacePath, "package.json"),
    `${JSON.stringify(
      {
        name: "memory-gui-project",
        version: "1.0.0",
        scripts: { test: 'node -e "process.exit(0)"' },
      },
      null,
      2,
    )}\n`,
    "utf8",
  );
  await writeFile(
    join(workspacePath, "src", "billing", "charge.ts"),
    "export function charge() {\n  return 'v1';\n}\n",
    "utf8",
  );
  await writeFile(
    join(workspacePath, "src", "billing", "retry.ts"),
    "export const MAX_RETRIES = 3;\n",
    "utf8",
  );

  await seedAgentDir(agentDir, { withOpenAiAuth: false, withDefaultModel: false });
  await writeFile(
    join(agentDir, "settings.json"),
    `${JSON.stringify(
      {
        defaultProvider: PROVIDER_ID,
        defaultModel: MODEL_ID,
        enabledModels: [`${PROVIDER_ID}/${MODEL_ID}`],
        packages: [],
        cacheWarming: "off",
        compaction: { enabled: false },
      },
      null,
      2,
    )}\n`,
    "utf8",
  );
  await writeProjectExtension(workspacePath, "scripted-memory-provider.ts", scriptedProviderSource);

  const harness = await launchDesktop(userDataDir, {
    agentDir,
    initialWorkspaces: [workspacePath],
    scrubProviderEnv: true,
    testMode: "background",
  });

  try {
    const window = await harness.firstWindow();
    await waitForWorkspaceByPath(window, workspacePath);

    await window
      .getByRole("complementary")
      .getByRole("button", { name: "New thread", exact: true })
      .click();
    await window
      .getByLabel("New thread prompt", { exact: true })
      .fill("Seed and explore billing files");
    await window.getByRole("button", { name: "Start thread", exact: true }).click();

    const timeline = window.locator(".timeline");
    await expect(timeline).toContainText("Seeded and explored (memoryTools=10)", {
      timeout: 30_000,
    });

    const statusOutput = await runSlashCommandForNotice(window, "/memory status");
    expect(statusOutput).toContain(`db: ${dbPath}`);
    expect(statusOutput).toContain("workspace: memory-gui-project |");
    expect(statusOutput).toContain("tasks: 1/3 | frozen: (none)");
    if (artifactDir) {
      await mkdir(artifactDir, { recursive: true });
      await writeFile(join(artifactDir, "e2e-memory-status.txt"), `${statusOutput}\n`, "utf8");
      await window.screenshot({ path: join(artifactDir, "gui-memory-status.png") });
    }

    // Three read/grep exploration turns must not decay the 100-point foreground memory.
    const recallAfterReadOnly = await runSlashCommandForNotice(window, "/memory recall");
    expect(recallAfterReadOnly).toContain("billing.entry");
    expect(recallAfterReadOnly).toContain("score=100 ");

    // 3-slot task switching freezes the current working set and restores full score on /memory back.
    const initialTasksJson = JSON.parse(
      await runSlashCommandForNotice(window, "/memory tasks"),
    ) as {
      tasks: Array<{ run_id: string; state: string; active_count: number; keys: string[] }>;
    };
    expect(initialTasksJson.tasks).toHaveLength(1);
    expect(initialTasksJson.tasks[0]).toMatchObject({
      run_id: "default",
      state: "foreground",
      active_count: 1,
      keys: ["billing.entry"],
    });

    const switchNotice = await runSlashCommandForNotice(window, "/memory task demo-b");
    expect(switchNotice).toBe("Foreground task: demo-b");

    const switchedTasksJson = JSON.parse(
      await runSlashCommandForNotice(window, "/memory tasks"),
    ) as {
      tasks: Array<{ run_id: string; state: string; active_count: number; keys: string[] }>;
    };
    expect(switchedTasksJson.tasks).toHaveLength(2);
    expect(switchedTasksJson.tasks[0]).toMatchObject({
      run_id: "demo-b",
      state: "foreground",
      active_count: 0,
    });
    expect(switchedTasksJson.tasks[1]).toMatchObject({
      run_id: "default",
      state: "frozen",
      active_count: 1,
      keys: ["billing.entry"],
    });

    const backNotice = await runSlashCommandForNotice(window, "/memory back");
    expect(backNotice).toBe("Foreground task: default");

    const recallAfterBack = await runSlashCommandForNotice(window, "/memory recall");
    expect(recallAfterBack).toContain("billing.entry");
    expect(recallAfterBack).toContain("score=100 ");

    // A turn executing edit + bash npm test applies regular decay capped to 1 step (100 -> 84.08964153).
    const composer = window.getByTestId("composer");
    await composer.fill("Edit and test charge implementation");
    await composer.press("Enter");
    await expect(timeline).toContainText("Edited and tested (memoryTools=10)", {
      timeout: 30_000,
    });

    const recallAfterEditAndTest = await runSlashCommandForNotice(window, "/memory recall");
    expect(recallAfterEditAndTest).toContain("billing.entry");
    expect(recallAfterEditAndTest).toContain("score=84.08964153");

    // Toggling "Agent memory" off in Settings -> Extensions removes /memory and memory_* tools, then restores both.
    const sessionKey = await activeSessionKey(window);
    await window.getByRole("button", { name: "Extensions", exact: true }).click();
    const list = window.getByTestId("extensions-list");
    const addons = list.locator("section", {
      has: window.getByRole("heading", { name: /Built into pi/ }),
    });
    const memorySwitch = addons.getByRole("switch", { name: "Enable Agent memory" });
    await expect(memorySwitch).toBeChecked();
    if (artifactDir) {
      await window.screenshot({ path: join(artifactDir, "settings-agent-memory-on.png") });
    }

    await memorySwitch.click();
    await expect(memorySwitch).not.toBeChecked();
    await expect(memorySwitch).toBeEnabled();
    if (artifactDir) {
      await window.screenshot({ path: join(artifactDir, "settings-agent-memory-off.png") });
    }
    const disabledSettings = JSON.parse(
      await readFile(join(agentDir, "settings.json"), "utf8"),
    ) as {
      extensions?: string[];
    };
    expect(disabledSettings.extensions).toContain("-builtin:agent-memory");

    await window.locator("button.secondary-surface__back").click();
    await expect
      .poll(
        async () =>
          (await getDesktopState(window)).sessionCommandsBySession[sessionKey]?.some(
            (cmd) => cmd.name === "memory",
          ) ?? false,
        { timeout: 15_000 },
      )
      .toBe(false);

    await composer.fill("/memory");
    const slashMenu = window.getByTestId("slash-menu");
    if (await slashMenu.isVisible()) {
      await expect(slashMenu).not.toContainText("/memory");
    }

    await composer.fill("Check active tools while disabled");
    await composer.press("Enter");
    await expect(timeline).toContainText("Tools checked (memoryTools=0)", { timeout: 15_000 });

    await window.getByRole("button", { name: "Extensions", exact: true }).click();
    await expect(memorySwitch).not.toBeChecked();
    await memorySwitch.click();
    await expect(memorySwitch).toBeChecked();
    await expect(memorySwitch).toBeEnabled();

    await window.locator("button.secondary-surface__back").click();
    await expect
      .poll(
        async () =>
          (await getDesktopState(window)).sessionCommandsBySession[sessionKey]?.some(
            (cmd) => cmd.name === "memory",
          ) ?? false,
        { timeout: 15_000 },
      )
      .toBe(true);

    await composer.fill("Check active tools after re-enabling");
    await composer.press("Enter");
    await expect(timeline).toContainText("Tools checked (memoryTools=10)", { timeout: 15_000 });

    const restoredStatus = await runSlashCommandForNotice(window, "/memory status");
    expect(restoredStatus).toContain("Agent Memory Status");
  } finally {
    await harness.close();
  }
});
