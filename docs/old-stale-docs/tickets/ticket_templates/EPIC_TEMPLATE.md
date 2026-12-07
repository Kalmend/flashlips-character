## Epic: [Epic Title]

<!--
TEMPLATE INSTRUCTIONS:
- Epics group related work into a cohesive initiative
- Should contain 3+ tickets to warrant epic status
- Focus on the "what" and "why" at a high level
- Individual tickets handle the "how" in detail
-->

**Status:** Planned | In Progress | Complete

### Summary
<!-- 2-3 sentences describing the initiative and its purpose -->


### Goals
<!-- Bulleted list of what this epic aims to achieve -->
- **Goal 1**: Description
- **Goal 2**: Description
- **Goal 3**: Description

### Out of Scope
<!-- Explicitly list what this epic does NOT cover (deferred to future work) -->
- Item 1
- Item 2

### Research & Prior Art
<!-- Optional: Include if relevant research was done -->

<!-- Table format for comparing approaches: -->
| System/Approach | Description | Key Takeaways |
|-----------------|-------------|---------------|
| Example 1 | How it works | What we learned |

### High-Level Architecture
<!-- Include ASCII diagrams or descriptions of the system design -->

```
┌─────────────────────────────────────────────────────────────────────┐
│                         COMPONENT NAME                              │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  Sub-component                                               │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### Key Design Decisions
<!-- Table of important architectural decisions -->
| Decision | Choice | Rationale |
|----------|--------|-----------|
| Decision 1 | Chosen approach | Why this was selected |
| Decision 2 | Chosen approach | Why this was selected |

### Implementation Plan
<!-- High-level phases or sequence of work -->
1. **Phase 1** — Description
2. **Phase 2** — Description
3. **Phase 3** — Description

### Deliverables & Tickets
<!-- Table tracking all tickets in this epic -->
| # | Ticket | Description | Status |
|---|--------|-------------|--------|
| 1 | `ticket_<domain>_001_<name>.md` | Brief description | Planned |
| 2 | `ticket_<domain>_002_<name>.md` | Brief description | Planned |
| 3 | `ticket_<domain>_003_<name>.md` | Brief description | Planned |

### Future Epics (Post-MVP)
<!-- Optional: Related future work that builds on this epic -->
| Epic | Description |
|------|-------------|
| **Future Epic 1** | What it would accomplish |

### Dependencies / Relations
<!-- What this epic depends on or enables -->
- **Consumes**: List epics/systems this builds upon
- **Enables**: List what future work this unblocks

### References
<!-- Links to related documents, external resources -->
- Related epic: `epic_<name>.md`
- External docs: [Link description](url)

---

## Status Updates

<!-- Add dated entries as the epic progresses. Example format: -->

### Status — 2025-11-19
- ✅ `ticket_xxx_001` Canonical schema published in shared types, validators per command type.
- ✅ `ticket_xxx_002` Command bus replaces legacy dispatcher. Commands validated, persisted transactionally.
- Migration script seeds new collection/indexes.
