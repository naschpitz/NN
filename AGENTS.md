# NN — Monorepo

C++20 + Qt6 + OpenCL neural-network monorepo: feedforward (ANN) and convolutional (CNN)
libraries with CPU/GPU backends, a CLI tool, and an HTTP inference server.

## Layout

```
NN/
  CMakeLists.txt     Top-level build toggle (BUILD_ANN / BUILD_CNN / BUILD_NN_CLI / BUILD_NN_SERVER)
  Common/            Header-only config structs (Common_*.hpp); NN_Common INTERFACE lib
  ANN/               Feedforward library (CPU + GPU). Leaf dependency.
  CNN/               Convolutional library; depends on ANN.
  NN-CLI/            CLI: train / predict / test / calibrate.
  NN-Server/         HTTP inference server (QTcpServer + CorePool).
  ANN/extern/OpenCLWrapper   OpenCL abstraction (git submodule).
  CNN/extern/OpenCLWrapper   OpenCL abstraction (git submodule).
```

Dependency order (PUBLIC-linked): **OpenCLWrapper → ANN → CNN → {NN-CLI, NN-Server}**.
Common headers: `#include "Common/Xxx.hpp"` from anywhere.

## Build

Single root build directory per profile:
- `build-dev/` — Debug (default, `./build.sh --development`)
- `build/` — Release (`./build.sh --release`)

```bash
./build.sh                       # development (Debug), all components → build-dev/
./build.sh --release             # release (Release), all components → build/
./build.sh --release --only NN-CLI
./build.sh --development --shared
```

`build.sh` configures the root `CMakeLists.txt` and builds every target in the selected
profile. `--only <ANN|CNN|NN-CLI|NN-Server>` restricts the configure to one component plus
its dependencies. `--static`/`--shared` select the Qt6 configure preset from the root
`CMakeUserPresets.json`; that file is read once at the root and inherited by all components
(no copies in subprojects). Without the preset file CMake uses the Qt6 on its default search
paths; an explicit `--static`/`--shared` requires the file. `build.sh` also runs
`git submodule update`.

Dependencies validated at configure time (CNN requires ANN).

### Prerequisites
- C++20 compiler (GCC ≥ 11 / Clang ≥ 12)
- CMake ≥ 3.14
- Qt6 (Core, Concurrent; NN-Server needs Network)
- OpenCL ICD + headers + GPU driver
- ncurses-wide (NN-CLI training UI)
- *Optional:* tcmalloc (lower RSS under heavy augmentation)

`CMakeUserPresets.json` at the repo root (gitignored, machine-specific) holds custom Qt6 kit
paths.

## Tests

No CTest wiring. Test binaries live under the root build tree:

| Component | Binary | Notes |
|-----------|--------|-------|
| ANN | `build/ANN/test_ann` | |
| CNN | `build/CNN/test_cnn` | |
| NN-CLI | `build/NN-CLI/test_nncli` | pass `--full` for long MNIST train/test |
| NN-Server | `build/NN-Server/test_endpoints`, `build/NN-Server/test_logger` | |

Use `build-dev/` for the development profile. Add tests for every new feature.

## Code style

Enforced by `.clang-format` (LLVM-based, 2-space indent, 120-col limit, Linux brace style) + pre-commit hooks.
**Match existing style in every file — even if you'd do it differently.**

### `.hpp` class layout
`public:` → `protected:` → `private:`. Within each: types → ctors/dtors → methods → members.
Each sub-group under `//-- Section Name --//`.

### `.cpp`
Implementations follow the `.hpp` order exactly. Separate every method with:
`//===================================================================================================================//`
Static member init at top; template instantiations at bottom.

### Naming
- Files: `<Prefix>_<Name>.{hpp,cpp}` (e.g. `CNN_CoreCPU.cpp`, `NN-CLI_Runner.cpp`)
- Namespaces: `ANN`, `CNN`, `NN_CLI` (PascalCase, not lowercase)
- Types: PascalCase · methods/vars: camelCase · member access: `this->`
- **No trailing underscores on member variable names** (e.g. `foo_` → `foo`).

### Namespace hygiene
- **Own-namespace `using` is OK** (e.g. `using namespace ANN;` in an ANN `.cpp`).
- **Foreign-namespace `using` is banned** — never `using namespace Common;` outside of Common.
- Headers: never `using namespace` any namespace.
- `using X = Y;` type aliases and `using Base::method;` base-member imports are fine — not namespace abuse.

## Principles

### Design

1. **No type branching in callers.** Adding a variant (activation, cost, layer) means one new `case` in the existing dispatch function — no parallel paths, no `if (type == X)` in callers.
2. **Extract temporaries.** Never inline `.data()`, `const_cast`, indexing into call arguments; use named locals.
3. **Tests for every feature.** Unit tests + integration through the full pipeline (train → predict → test).
4. **Concurrency.** CPU cores parallelize per-batch on a thread pool, invoking callbacks inside that region. Each core uses its own pool — never a shared global one. Running pool-using work from a training callback risks deadlock (see `deadlock-triage` skill).

### Behavior

#### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

#### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

#### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

#### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

## Commit conventions

Conventional commits (`feat` / `fix` / `refactor` / `perf` / `test` / `docs` / `chore` / `build` / `ci`).
Imperative subject, body explains **why**. **Never** add `Co-Authored-By`.
**One commit per bead (mandatory):** when a bead's acceptance criteria pass, commit only the
files belonging to that bead with its ID in the subject (e.g. `fix(cli): ... [nn-a1b2c]`).
Never bundle multiple beads into one commit and never leave a completed bead uncommitted.
Push only when asked.

## Pre-commit hooks

- **clang-format** (v18.1.8) — excludes `extern/` and `libs/`
- **Local blank-line script** (`scripts/ensure-blank-lines.py`) — ensures blank lines around if/else/try/catch in C/C++ — excludes `extern/` and `libs/`

## Pre-push hook

`.beads/hooks/pre-push` runs `scripts/run-tests.sh` after the beads block. The gate builds
the Release profile (`./build.sh --release`) and runs the test binaries; a failure aborts
the push. GPU-dependent suites (ANN, CNN and NN-Server endpoints) are skipped with a message
when no OpenCL platform/device is available; `test_nncli` (quick) and `test_logger` always
run.

## OpenCLWrapper

Submodule at `ANN/extern/OpenCLWrapper` and `CNN/extern/OpenCLWrapper` (same remote, two working trees).
Edit in the submodule, then bump the pointer (see `submodule-sync` skill).
Clang-format and blank-line hooks exclude `extern/` — submodule files are not reformatted.

## Component notes

- **ANN** — feedforward library; `ANN_CoreCPU*` / `ANN_CoreGPU*` backends, activation/cost functions, device abstraction. Leaf dependency. → `ANN/AGENTS.md`
- **CNN** — conv/pool/norm/residual layers; `CNN_CoreCPU*` / `CNN_CoreGPU*`. Depends on ANN, transitively exports it. → `CNN/AGENTS.md`
- **NN-CLI** — JSON-config CLI; modes `train`/`predict`/`test`/`calibrate`; `--device cpu|gpu`. Sources in `NN-CLI_*Runner.*`, `main.cpp`. → `NN-CLI/AGENTS.md`
- **NN-Server** — QTcpServer HTTP server; `CorePool` manages ANN/CNN instances thread-safely; request routing, JSON I/O, model loader, image processing. → `NN-Server/AGENTS.md`
- **Common** — header-only config/result structs (`Common/Common_*.hpp`); INTERFACE library `NN_Common`.

## Beads workflow

All work MUST be tracked in Beads (`bd`). Per task:

```
(bd ready OR bd create) → bd update <id> --claim → implement → targeted checks → git commit [<id>] → bd close <id>
```

1. **Always start with a bead (create if missing):** check `bd ready`; if no open bead
   covers the task, create one with `bd create` (following
   [docs/BEAD-NAMING.md](docs/BEAD-NAMING.md)) before editing any file. Decompose
   multi-part work into one bead per deliverable/commit.
2. **Claim and read:** `bd update <id> --claim` then `bd show <id>` — the bead is the spec.
3. **Verify:** run the targeted checks in the bead's `## Verify` section.
4. **Commit the bead:** stage only the files belonging to that bead and commit with its ID in
   the subject. One bead per commit; never bundle multiple beads and never leave a completed
   bead uncommitted.
5. **Close the bead:** immediately after the commit succeeds, run
   `bd close <id> --reason "..."` once the acceptance criteria pass.

- Bead IDs, titles, body template, granularity, relations and type/priority/label rules:
  [docs/BEAD-NAMING.md](docs/BEAD-NAMING.md). Project prefix: **`nn`**.
- Commits are mandatory per bead (see commit conventions above); push (`git push` or
  `bd dolt push`) only when asked.
- The managed "Beads Issue Tracker" blocks below are subordinate to the repository's
  explicit per-bead create/commit/close rules above.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:46cd31e7 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
