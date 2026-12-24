# Bead Naming & Authoring Policy

Portable issue-authoring policy for this repository. The only project-specific part is the
ID prefix: **`nn`**. Everything else applies unchanged to any issue tracker (bd/beads,
Linear, GitHub Issues) — only the ID format changes.

Who does what:

- The planner (human or agent) creates every bead with the full spec below and its real
  dependencies.
- The implementer claims the bead, treats it as the authoritative spec, implements, runs
  the targeted checks, and closes it only when the acceptance criteria pass.

## 1. ID — never invent, never renumber

- The ID belongs to the tracker. Agents never choose it.
- Top-level bead: `<project-prefix>-<hash>` → `nn-7ka2u`.
- Epic child: `<parent-id>.<n>` → `nn-41qjj.167`.
- `<n>` is **sequential per parent**, not global. If the epic already has children
  `.97`…`.161`, the next batch starts at `.164`.
- An ID burned by a rejected creation (`.172`) is **never reused**; the next one is `.173`.
- Never put an ID in a title, a test name, or a filename. In commits, yes:
  `fix(cli): ... [nn-41qjj.167]`.

## 2. Title — one sentence, outcome-oriented

Format:

```
<Program/Phase/Component>: <verifiable outcome> [(BUG FIX)]
```

Rules:

1. Component or program/phase prefix when it helps disambiguate: `NN-CLI:`, `NN-Server:`,
   `CNN:`, `ANN:`.
2. Start with the deliverable, not the activity: "validation report groups metrics per
   source dataset", not "work on the report".
3. Be specific enough to distinguish it from another bead in the same program:
   "… (no retry after the first empty frame)".
4. Bug: mark `(BUG FIX)` and name the symptom/root cause, not the solution:
   "CNN (BUG FIX): residual skip pairs mismatched channels — shape-mismatch bug".
5. ~50–72 characters. If it does not fit, the scope is probably too large.
6. Consistent language. This repository is **English** (see AGENTS.md); do not mix.
7. No emoji, no "TODO", no ID. The title must make sense standalone in `bd ready` /
   `bd list`.

## 3. Body — the issue is the plan

Portable template:

```markdown
## Goal
Why it exists, expected outcome, link to the epic/parent.

## Do
1. Atomic step
2. Atomic step

## Do NOT
- Out of scope
- File/area that must not be touched

## Verify
Targeted commands (never the full suite), run from the repo root:
`./build-dev/NN-CLI/test_nncli` (or `./build/NN-CLI/test_nncli` for a release build)

## Acceptance criteria
- [ ] binary and observable
- [ ] binary and observable

## Context
Files, decisions, constraints, links.

## Dependencies
- blocked-by: <id>
```

Test binaries (see AGENTS.md § Tests): ANN → `test_ann`; CNN → `test_cnn`; NN-CLI →
`test_nncli`; NN-Server → `test_endpoints`, `test_logger`.

The central point: **verifiable acceptance criteria**. "It works" is not a criterion;
"test X passes and the report contains section Y" is.

## 4. Granularity

- One bead = one atomic change = one commit = one acceptance criterion.
- If verification depends on two independent changes, split.
- If the change is trivial and independent, do not split.
- Do not mix bug + refactor + docs in the same bead.
- Epic for a multi-phase program; children carry the component prefix; `discovered-from` for
  defects found while executing.
- Copy the discipline, not the size. A normal feature is 1–10 beads.

## 5. Hierarchy and relations

| Relation | Use |
|---|---|
| parent-child | Epic decomposition |
| blocks / blocked-by | Real execution ordering |
| discovered-from | Defect/new work found while executing |
| related | Loose association, non-blocking |

A dependency exists only when there is a real order (e.g. 165 depends on 164 because it
uses the helper). "It would be better together" is not a dependency; it is a wave.

## 6. Type, priority, label

- Types: `epic`, `feature`, `bug`, `task`, `chore`.
- Priority: `0` critical → `4` backlog.
- Label: area/component (`ann`, `cnn`, `cli`, `server`, `common`, `docs`, `build`). Never a
  status label — status is the status field.

## 7. Fit with the workflow

- The planner creates the bead with the complete spec and dependencies.
- The implementer reads the bead from the tracker as the authoritative spec, claims it,
  implements, runs the targeted checks, commits the bead's files with its ID in the subject,
  and closes it only after the acceptance criteria pass.
- One commit per bead is mandatory (AGENTS.md): commit only that bead's files with its ID in
  the subject (`[<bead-id>]`), then close it. Never bundle multiple beads and never leave a
  completed bead uncommitted. Push only when asked. A test describes behavior and never
  contains a bead ID.
- The managed "Beads Issue Tracker" blocks in AGENTS.md are subordinate to the
  repository's explicit per-bead create/commit/close rules.

## 8. Example titles that work

| Title | Why it works |
|---|---|
| NN-CLI: config sample paths and external validation | Epic: the whole program in one sentence |
| NN-CLI: resolve train/validation/test sample paths from config | Component prefix + deliverable |
| NN-CLI: accept --val-samples as external validation | Names the observable interface |
| NN-CLI docs: README/examples for sample paths and --val-samples | Documentation bead with the exact deliverable |
| CNN (BUG FIX): residual skip pairs mismatched channels — shape-mismatch bug | Marks bug + symptom/root cause |
| NN-Server: reject malformed predict requests with 400 (no crash on empty image) | Observable behavior in the parenthesis |

## 9. Anti-patterns

- "Fix bug", "Improvements", "Adjustments", "Refactor".
- A title describing an activity ("study X") with no deliverable.
- One bead with three subjects.
- Subjective acceptance criteria ("looks good").
- Manual, renumbered, or copied-from-another-project ID.
- A Markdown TODO list running in parallel with the tracker.
- A bead with no verification command.
- A test name containing a bead ID.

## 10. Ten-second checklist

- Can you tell what to do from the title + acceptance alone?
- Does it have exactly one deliverable?
- Does it have a targeted verification command?
- Does it have a scope guard (`Do NOT`)?
- Are dependencies explicit and real?
- Was the ID generated by the tracker?
- Does the title distinguish it from another bead in the same epic?
