# Agent & Contributor Guidelines

## Running Tests

Always run pytest **without** `2>&1` redirection on Windows PowerShell:

```powershell
# Correct — failure tracebacks and stdout are visible
.venv\Scripts\python.exe -m pytest scripts/tests/ -q --tb=short

# Wrong — 2>&1 merges stderr into stdout before PowerShell's pipeline sees it,
# which suppresses pytest's failure output and stack traces
.venv\Scripts\python.exe -m pytest scripts/tests/ -q --tb=short 2>&1
```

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
| `# BUG:`, `# FIX:` in production code | Post-mortems belong in commit messages, not comments | Move to a commit message or ADR |
| `# OLD (…): …` alongside `# NEW (…): …` | Inline before/after is a diff, not a comment | Delete; use `git log` for diffs |
| `# See ADR-XXX for historical details` | Fine if the ADR exists; bad if pointing at change history | Allowed only when the ADR explains a non-obvious *current* design choice |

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

**ADR-XXX files** are design decision records. They are the correct place to record:
- What alternatives were considered
- What was changed and why
- Historical context

Keep that history in ADRs, not in source code comments.

**Ticket files** (`tickets/`) track work in progress and completed tasks. Change history
belongs there, not in source comments.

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
        "Run: python -m flash_lips.scripts.data.extract_blendshapes --name <character>"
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

### What is allowed

A fallback is legitimate only when the degraded path is **explicitly documented,
tested, and intentional** — e.g., the ellipse mask fallback in `MaskGenerator` when
landmarks are unavailable, which is a real supported mode with its own test coverage.
The distinction: optional feature that the system was designed to work without, versus
required input that the system cannot function correctly without.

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
