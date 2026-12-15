# Agent & Contributor Guidelines

## Branches

- **`dev`** (tracks `origin/dev`): work is committed here as it lands: code, tests and
  ticket docs (`docs/tickets/`), in logical commits.
- **`main`**: releases. A batch of `dev` is merged into `main` once an experiment has
  shown that it improves the model; untested work stays on `dev`.
- Every training or profiling run whose results go into a ticket runs from a
  committed revision, and the ticket records the commit hash, so that each
  number can be traced to the code that produced it.
- Subagents leave their changes uncommitted. The session that started them reviews the
  changes, runs the tests and commits.
- Several agents may share one working tree. Never run `git stash`, `git checkout -- <file>`,
  `git reset` or `git clean` there: they change other agents' files under them. To compare
  with an earlier revision, use `git show <rev>:<path>` or a separate `git worktree`.
- The repository is public. Never commit instance IDs, IP addresses, key file names,
  account numbers or other projects' names. Those settings live in the gitignored
  `.env` (see `.env.example`).

## Project management

The project's state lives in the repository, not in any agent's private memory. Whatever
another agent, or the same agent on another machine, needs in order to carry on goes into
the files below.

### Where things are recorded

| File | What it holds |
|---|---|
| `docs/tickets/` | Every piece of work as a ticket; the conventions are in its `README.md`. Each epic has an index with a short status per ticket |
| `docs/tickets/OVERVIEW.md` | Where things stand: every trained model (name, run folder, commit, host, status, checkpoints kept), what is running, the roadmap and Oliver's order. Read it first |
| `docs/tickets/RECIPE.md` | One row per design choice: what the recipe uses, what lost to it, what is running, what nobody has tried |
| `docs/PIPELINE.md` | The pipeline step by step, from a video to a lip-synced video, and the paper's against it |
| `docs/tickets/leaderboard.html` | Every scored Stage 1 checkpoint on Framing A, built from `docs/tickets/leaderboard_runs.json` by `python -m flash_lips.scripts.evaluation.leaderboard` with the thresholds its `about` names. The five-point crop's runs are in `leaderboard_five_point.html` |
| `docs/tickets/research/DECISIONS.md` | Oliver's decisions; they win over the research documents |
| `scripts/deployment/README.md` | How to use the training hosts |

### Keeping the record current

Update the record in the same session as the event, and commit it.

| When | Update |
|---|---|
| A run is launched | Its row in OVERVIEW's models table (plain name, run folder, what it tests, commit, host, "Training (since <time> UTC)"), and the ticket's list of runs with the commit |
| A run ends or is stopped | Its row's status. For a stopped run, the ticket says at which epoch and why |
| A run is scored on the selection clip | Its entry in `leaderboard_runs.json` and the rebuilt `leaderboard.html`; the results in its ticket; OVERVIEW's "Where we are" if they change the picture |
| Oliver decides | The ticket's status and its decision; RECIPE.md's row; the epic's index; OVERVIEW's decisions and roadmap; `DECISIONS.md` if the decision holds for the whole project |
| Checkpoints are deleted | The "Checkpoints kept" column of OVERVIEW's models table |
| A ticket's status changes | Its row in the epic's index |

- Date every status: "In progress (2026-12-13): ...".
- An index row's status is a sentence or two. The detail stays in the ticket.

### Experiments

- **A deviation from the paper is not a defect** (D1). The repo's choice is the incumbent: it
  stays until a run on the same data and budget shows that the alternative is better without
  losing elsewhere, speed included. Code that contradicts its own comments, README or config
  is a bug, and bugs are fixed before experiments (D2).
- **One change at a time.** A Stage 1 model differs from the reference model in one axis (the
  hole, the training mix or the crop). A combined run then tests whether the gains add up.
- **Two seeds, 42 and 43,** for any arm a decision rests on. Write the adoption rule into the
  ticket before the runs, for example: "adopted only if both its seeds place above both
  incumbent seeds by DA-03's rule on the selection clip, and the test clip does not reverse it".
- **Checkpoints are picked on the selection clip** by DA-03's rule
  (`scripts/evaluation/pick.py`) and reported on the test clip. Never pick on the test clip.
- **Early-stop rules only alert.** When one trips (EX-18's: from epoch 10, three epochs in a
  row with self-driven Sync-C below 4.0 and cross-driven r below 0.3), look at the curves and
  decide whether to stop the run with `ec2 kill`. Nothing kills a run on its own.
- **Research tickets** go to a subagent on the strongest available model, with a
  self-contained brief. It writes only its output document; the main session updates the
  statuses.
- **Experiment tracking stays local and portable:** the tickets, the leaderboard, the score
  files and TensorBoard logs. No hosted tracker (Weights & Biases and the like). A
  self-hosted one is added only when these stop being enough.

### Naming models

The scheme is in OVERVIEW's "How models are named":
- A name says what the training tested: the one axis in which it differs from the reference
  model, for example "Rectangle hole".
- #1 is seed 42, #2 is seed 43.
- A checkpoint is "<name>, EMA epoch N", or "<name>, epoch N (lowest validation loss / best
  sync / final)": "Union hole #1, EMA epoch 29".
- In reports, never a seed or a run folder alone. Lead with the plain name, the ticket ID after it.

### Training hosts

Usage is in `scripts/deployment/README.md`. Beyond it:
- **Launch from a committed revision.** `ec2 train` and `ec2 job` upload the working tree,
  uncommitted and untracked files included, so launch from a separate worktree checked out at
  the commit (`git worktree add --detach ../flashlips-character-wt <rev>`, then
  `git -C ../flashlips-character-wt checkout --detach <rev>` for the next launch). Record the
  commit in the ticket.
- **GPUs:** take one with `--gpu auto`, and never override another job's GPU lock. A host with
  four GPUs pays only with several jobs at once.
- **Disk:** check `df -h /` before a run. A Stage 1 run with
  `training.keep_ema_every_n_epochs=5` takes about 30 GB, and a full disk loses the
  checkpoint being saved.
- **Waiting for a run:** poll `{root}/runs/<run>/exit_code`, which appears when the run ends.
  Never count log lines. Raise one alert per run, as it ends or fails.
- **Deleting on a host** (Oliver's rules; anything else is his call):
  - a finished run's non-EMA `*_latest_epochNNN.pt` files, once its `*_final.pt` exists;
  - the checkpoints of a run whose arm has been ruled out. Its logs, code and scores stay;
    name the runs in the report;
  - temporary artifacts with no further value, such as transfer packs and scratch copies
    (Oliver, 2026-12-14).
- **Ours on a host:** only `EC2_REMOTE_ROOT` and the idle watchdog's files. Leave `~/.cache`
  alone.
- **No changes to cloud infrastructure** (instance types, volumes, networks) without Oliver's
  approval.
- **Score on the hosts.** Fetch only the checkpoints someone will open:
  `--checkpoints none` or `ema-best` by default.

### The development machine

- One heavy job at a time: anything on the GPU, scoring, tests that build models. Check the
  running processes first, and tell subagents to.
- Cap threads at 8: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `torch.set_num_threads`.
- Its GPU is for tests and small experiments. Training goes to the hosts.

### Reporting to Oliver

- A question for a decision stands on its own: what the thing is, in plain words; the options;
  their trade-offs; a recommendation.
- Results or videos he is asked to look at come with what they test, what each panel is, and
  the numbers to compare against what he sees.

## Running Tests

Always run pytest **without** `2>&1` redirection on Windows PowerShell:

```powershell
# Correct — failure tracebacks and stdout are visible
.venv\Scripts\python.exe -m pytest scripts/tests/ -q --tb=short

# Wrong — 2>&1 merges stderr into stdout before PowerShell's pipeline sees it,
# which suppresses pytest's failure output and stack traces
.venv\Scripts\python.exe -m pytest scripts/tests/ -q --tb=short 2>&1
```

## Renaming and Moving Files

Always use `git mv` to rename or move **tracked** files. Using PowerShell's
`Rename-Item` or `Move-Item` on a tracked file causes git to see a deletion,
and VS Code's SCM will automatically restore the "deleted" file from the index,
creating a ghost copy alongside the new one.

```powershell
# Wrong — git sees delete + untracked new file; VS Code SCM restores the ghost
Rename-Item scripts/data/old.py scripts/data/new.py

# Correct — git stages a rename atomically; SCM stays clean
git mv scripts/data/old.py scripts/data/new.py
```

`git mv` requires the destination directory to already exist on Windows:

```powershell
New-Item -ItemType Directory -Force scripts/preprocessing | Out-Null
git mv scripts/data/foo.py scripts/preprocessing/foo.py
```

For **untracked** files (not yet committed), `Move-Item` is fine — git has no
record of them to restore.

## Comment and Documentation Hygiene

### The Core Rule
Comments must describe **what the code is**, not what it used to be.
A comment is read by someone with zero knowledge of the project's history.
If a comment requires knowing a previous version of the code to make sense, it is wrong.

### Fix On Sight
If you encounter any of the anti-patterns below while reading or editing a file,
fix them in the same commit. Do not leave them for a dedicated cleanup pass.

### Anti-Patterns — Never Write These

| Pattern | Why it fails | Fix |
|---------|-------------|-----|
| `# replaces frozen neural backbone` | Reader has no prior state to compare to | Delete the comment, or say what it IS |
| `# unchanged` | Unchanged from what? Reader sees only the current code | Delete it |
| `# Path 2 — unchanged` | Architecture labels tied to a refactor that is now the baseline | Use descriptive names, not ordinal paths |
| `# now uses X` | "Now" implies a before — there is no before | Say `# uses X` |
| `# removed Y` | Y is not in the code, so this is noise | Delete it |
| `# Dataset now returns frames directly` | "Now" makes this historical | Delete or rephrase to `# frames from dataset` |
| `# D1/D2/D4 fix` | Internal ticket numbers are opaque to anyone not on that sprint | Delete the ticket reference, explain the decision if needed |
| `# NEW:`, `# ADDED:` prefix | "New" is relative to a moment in time that passes | Delete the prefix; the code speaks for itself |
| `# BUG:`, `# FIX:` in production code | Post-mortems belong in commit messages, not comments | Move to a commit message or ticket |
| `# OLD (…): …` alongside `# NEW (…): …` | Inline before/after is a diff, not a comment | Delete; use `git log` for diffs |
| `# See ticket_XXX for historical details` | Fine if the ticket exists; bad if pointing at change history | Allowed only when the ticket explains a non-obvious *current* design choice |

### Good Comment Patterns

```python
# Blendshape MLP: 52-D pre-extracted blendshapes → 128 → M (trainable)
self.blendshape_mlp = ...

# z_lips is tiled spatially — paper §3.1.1: "expanded spatially by replication"
z_lips_spatial = z_lips.unsqueeze(-1).unsqueeze(-1).expand(...)

# M-dim: z_main and z_add live in the same latent space, so they are summed
z_lips = z_main + z_add
```

Comments explain **why** a non-obvious design choice was made (e.g. citing a paper section),
or clarify a subtle invariant. They do not narrate what changed.

### Documentation Files

**Ticket files** (`docs/tickets/`) are the correct place to record design decisions within the scope of a ticket:
- What alternatives were considered
- What was changed and why
- Historical context

Keep history in tickets and design decision documents, not in source code comments.

**Docstrings** describe the current interface: arguments, return values, raised exceptions,
and non-obvious behaviour. They must not describe what the function used to do.

### Naming

Avoid ordinal architecture labels like `Path 1`, `Path 2`, `Stage A`, `Branch B`.
These become meaningless after any refactor. Use descriptive names:
- `blendshape_branch` not `Path 1`
- `mouth_crop_branch` not `Path 2`

### Commit Messages

Commit messages are the right place for:
- What changed and why
- What was removed
- Migration notes

If something is worth noting about a change, put it in the commit message, not a comment.

## Fail Fast — No Silent Degradation Fallbacks

Training code must raise an error when required inputs are missing. Never substitute
a zero tensor, random noise, or a "default" value as a silent fallback for missing data.

### The Rule

If a file, array, or model is **required** for the computation to be correct, its
absence is a hard error. Raise `FileNotFoundError` or `ValueError` immediately,
with a clear message telling the user exactly what to run to fix it.

```python
# Wrong — trains silently with broken inputs; no indication anything is wrong
if blendshapes_path.exists():
    self._blendshapes = np.load(blendshapes_path)
else:
    self._blendshapes = None
    logger.warning("Blendshapes not found, falling back to zero vectors.")

# Correct — fails immediately with an actionable message
if not blendshapes_path.exists():
    raise FileNotFoundError(
        f"Blendshapes not found: {blendshapes_path}. "
        "Run: python -m flash_lips.scripts.preprocessing.extract_blendshapes --name <character>"
    )
self._blendshapes = np.load(blendshapes_path)
```

### Why

1. **Silent wrong results are worse than a crash.** A model trained on zero blendshapes
   silently loses the expression branch. The loss may still decrease; you only notice
   at evaluation when nothing works.
2. **Fallback paths add dead code.** Every `if data is None` branch downstream must be
   maintained, tested, and read. If the branch should never execute in practice, it
   is pure overhead.
3. **Debugging cost.** Diagnosing why a run underperformed is far harder than reading
   a `FileNotFoundError` at startup.

---

## Constants and Magic Numbers

Never hardcode a value in a test (or anywhere else) that already exists in a config or
production module. Duplicate constants go out of sync silently.

```python
# Wrong — will silently test the wrong value if config changes
M = 32
BS = 52

# Correct — single source of truth
from flash_lips.scripts.models.config import FLASHLIPS_ENCODER_CONFIG
M  = FLASHLIPS_ENCODER_CONFIG.Z_LIPS_DIM
BS = FLASHLIPS_ENCODER_CONFIG.BLENDSHAPE_DIM
```

This applies to: model dimensions, learning rates, file names, split ratios, threshold
values — any constant that has a canonical home in a config or constants module.
