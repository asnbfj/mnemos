# Third-Party Licenses

This repository vendors the complete source of two MIT-licensed upstream projects. Their license files and copyright notices are preserved unmodified in their respective directories.

## pi/

- Upstream: https://github.com/earendil-works/pi-mono
- License: MIT, Copyright (c) 2026 Earendil Inc.
- Location in this repository: `pi/LICENSE`
- Local modifications: `packages/coding-agent/src/extensions/agent-memory/` (new), registration in `packages/coding-agent/src/extensions/index.ts` and `src/index.ts`, test suite `packages/coding-agent/test/suite/agent-session-agent-memory.test.ts`.

## apps/desktop/

- Upstream: https://github.com/minghinmatthewlam/pi-gui
- License: MIT, Copyright (c) 2026 Matthew Lam
- Location in this repository: `apps/desktop/LICENSE`
- Local modifications: Pi SDK linked to the in-repo `pi/` tree, `agent-memory` registered as a Pi add-on in `packages/pi-sdk-driver/src/pi-addon-extensions.ts`, default memory database path in `apps/desktop/electron/main.ts`, related tests.

## Original work

`memory/`, `tests/`, `demo.py`, `benchmark.py`, `docs/harness/`, and `pi/packages/coding-agent/src/extensions/agent-memory/` are original to this project and released under the MIT license in `LICENSE`.
