# Mnemos

面向长任务编码 Agent 的记忆 Harness 平台。由三层组成：一个确定性的本地记忆引擎、一个嵌入 Pi agent loop 的扩展层，以及一个桌面 GUI。

Mnemos 解决的问题是：agent 在几十上百轮工具调用的长任务里，上下文会被探索性噪声稀释，主线记忆被挤出工作集，切换子任务后新旧记忆混杂。Mnemos 用程序控制边界，用图谱和事件驱动决定"此刻该记住什么"，并把记忆淘汰做成可观测、可回放的过程。

## 四个核心机制

**程序控制边界，模型只做语义判别。** 记忆的写入、修订、撤回、授权、隔离全部由程序强制执行。workspace / private / session / global 四级空间隔离，`(space, key)` 在 active 状态下唯一，乐观并发用 `expected_version` 检测冲突，幂等键去重，不可信文本只能进入 `proposals` 等待宿主批准。模型可以判断"这条记忆值不值得沉淀"，但不能越过这些边界。

**事件驱动的图谱聚焦。** 实体、关系边和观察信号构成图谱。每次工具调用、用户输入、错误发生都会上报观测，程序在图上做有界扩散，把和当前任务相关的记忆推到工作集前排。`required` 固定约束永远优先装入，其余候选按分数和 Token 预算裁剪。

**工作集衰减与三段阈值。** 工作集里每条记忆有分数，按半衰期逐步衰减。60 分以上激活进入上下文，40 到 60 之间维持，低于 20 淘汰。只读探索和只读 shell 不推进衰减步数，同轮多次写入封顶为一步，连续 4 个零衰减轮次后兜底衰减一次。这样长任务里的主线记忆不会被几十次 `read`/`grep` 冲走。

**任务槽位与回跳。** 同一会话切换子任务时，旧任务的工作集整体冻结在后台槽位里，不占当前预算也不衰减。最多保留 3 个槽位，按最近使用淘汰。提到旧任务的实体或执行 `/memory back` 可以满血恢复。上一个任务最多 2 条摘要以极窄的尾部预算附在召回包末尾，兜住"刚才那个问题呢"这种指代式回跳。

## 目录结构

```
mnemos/
├── memory/                 Python 记忆引擎（仅标准库 + SQLite）
│   ├── store.py            数据模型、空间隔离、runs 表
│   ├── context.py          observe / search / package / runs / prune_runs
│   ├── api.py              公开操作与分发
│   ├── semantic.py         propose / decide / audit / train / replay
│   ├── learning.py         反馈学习与策略门禁
│   ├── maintenance.py      outbox 异步索引维护
│   └── bridge.py           stdio JSON-line 桥，宿主通过它调用引擎
├── tests/                  引擎测试（26 项）
├── demo.py  benchmark.py   联调演示与性能基线
├── pi/                     Pi agent harness 完整源码（fork 自 earendil-works/pi-mono）
│   └── packages/coding-agent/src/extensions/agent-memory/
│                           Mnemos 的 Pi 扩展：钩子、信号提取、工具注册、斜杠命令
└── apps/desktop/           桌面 GUI 完整源码（fork 自 minghinmatthewlam/pi-gui）
    └── packages/pi-sdk-driver/   嵌入 Pi SDK，并把 agent-memory 注册为 Pi add-on
```

## 快速开始

### 只跑记忆引擎

需要 Python 3.10 以上，无需任何依赖。

```sh
python3 -B demo.py
python3 -B -m unittest discover -v
python3 -B benchmark.py --size 1000
```

### 在 Pi CLI 中使用

`pi/` 目录是完整的 Pi 源码树，`agent-memory` 已作为内置扩展注册。

```sh
cd pi
npm install
npm run hydrate:model-data      # 生成模型目录数据（上游未纳入版本控制）
npm run build:offline
export PI_AGENT_MEMORY_DB="$PWD/../.pi-memory/memory.sqlite"
node packages/coding-agent/dist/cli.js
```

进入 Pi 后：

```
/memory status          查看引擎状态、当前 workspace、任务槽位
/memory tasks           列出前台和后台冻结槽位
/memory task <name>     切换或新建任务槽位
/memory back            回到上一个任务
/memory recall <query>  手动召回
/memory proposals       查看待审核提案
/memory decide <cid>    批准提案
```

### 启动桌面 GUI

需要 Node.js 22.19 以上和 pnpm 10。

```sh
cd apps/desktop
pnpm install
pnpm --filter @pi-gui/desktop dev
```

GUI 与 CLI 共用 `~/.pi/agent` 下的会话、模型和认证配置。记忆数据库默认在仓库根目录的 `.pi-memory/memory.sqlite`，可用 `PI_AGENT_MEMORY_DB` 覆盖。

## 配置

| 变量 | 作用 | 默认 |
|---|---|---|
| `PI_AGENT_MEMORY_DB` | 记忆数据库路径 | `<agentDir>/agent-memory/memory.sqlite`，GUI 开发模式下为仓库根的 `.pi-memory/memory.sqlite` |
| `PI_AGENT_MEMORY_ENGINE_DIR` | Python 引擎目录（含 `memory/bridge.py`） | 从 `cwd` 和包所在目录向上查找 |
| `MNEMOS_GOOGLE_OAUTH_CLIENT_ID` | Google AI Ultra 计划的 OAuth 客户端 ID | 未设置则不注册该 provider |
| `MNEMOS_GOOGLE_OAUTH_CLIENT_SECRET` | 同上，客户端 secret | 同上 |

Google AI Ultra 计划需要应用自己的 OAuth 客户端，Google 按应用单独审批。Pi 上游内置的客户端不能给其他应用使用，所以 Mnemos 不携带任何客户端凭据。需要这个计划时，在 Google Cloud Console 注册一个 `Desktop app` 类型客户端，并通过上面两个变量提供。

## 记忆引擎接口

宿主通过 stdio JSON-line 调用 `memory.bridge`，7 组操作：

| 操作 | 作用 |
|---|---|
| `recall` | 按 key、ID、实体、文本召回，返回 `required` 和按预算裁剪的 `optional` |
| `remember` | 写入 fact / preference / experience / rule，带 scope、source_ref、幂等键 |
| `revise` | 带 `expected_version` 的乐观并发修订 |
| `read` | 按 ID 读取正文、摘要、证据和历史版本 |
| `forget` / `progress` | 撤回记忆并查询异步清理进度 |
| `link` | 建立 related / topic / fixed 有向边 |
| `observe` | 上报实体和引用信号，驱动图谱聚焦和工作集衰减 |
| `feedback` | 按 request_id 记录 exposed / adopted / verified / success 生命周期 |
| `propose` | 把不可信文本暂存为候选提案 |
| `runs` / `prune_runs` | 查询和清理当前会话的任务槽位 |

完整的调用方式和 SQLite 表结构见 `docs/harness/spec.md`。

## 设计约束

- 记忆引擎只用 Python 标准库和文件型 SQLite，无外部服务。
- 语义处理默认 `offline`，所有抽取、打分、裁剪都是确定性的，同一输入同一输出。
- 边权重和阈值策略有版本号，`train` 产出的策略要过 `replay` 门禁才能 `activate`，可随时 `rollback`。
- 所有写入强制记录 `source_ref`，默认 `scope=private`。

## 上游与许可

本仓库包含两个 MIT 许可的上游项目的完整源码，它们的版权声明和许可证原样保留在各自目录下。

- `pi/` 来自 [earendil-works/pi-mono](https://github.com/earendil-works/pi-mono)，Copyright Earendil Inc.
- `apps/desktop/` 来自 [minghinmatthewlam/pi-gui](https://github.com/minghinmatthewlam/pi-gui)，Copyright Matthew Lam

`memory/` 和 `pi/packages/coding-agent/src/extensions/agent-memory/` 为本项目的原创代码。整个仓库以 MIT 许可发布，见 `LICENSE` 和 `THIRD_PARTY_LICENSES.md`。
