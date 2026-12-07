# Ticket Templates Guide

This folder contains standardized templates for creating tickets. Use the appropriate template based on the type of work being documented.

## Template Selection

| Template | When to Use |
|----------|-------------|
| `EPIC_TEMPLATE.md` | Large initiatives spanning multiple tickets (3+ tickets), architectural changes |
| `FEATURE_TICKET_TEMPLATE.md` | New features, enhancements to existing features |
| `BUG_TICKET_TEMPLATE.md` | Bugs, defects, unexpected behavior |
| `TECH_DEBT_TICKET_TEMPLATE.md` | Refactoring, code cleanup, performance improvements |
| `RESEARCH_TICKET_TEMPLATE.md` | Spikes, investigations, decision-making, prototypes |
| `SECURITY_TICKET_TEMPLATE.md` | Security vulnerabilities, authorization issues, data protection, hardening |

## Naming Conventions

### Epics
```
epic_<domain>_<short_description>.md

Examples:
- epic_user_authentication_system.md
- epic_api_integration.md
- epic_database_migration.md
```

### Tickets
```
ticket_<domain>_<sequence>_<short_description>.md

Examples:
- ticket_auth_001_user_registration.md
- ticket_api_002_endpoint_implementation.md
- ticket_tech_debt_001_refactor_legacy_code.md
```

**Domain prefixes used:**
- `feature_<domain>` — Feature-specific work (e.g., `feature_auth`, `feature_api`)
- `tech_debt` — Technical debt and refactoring
- `auth` — Authentication and authorization
- `security` — Security vulnerabilities and hardening
- `infrastructure` — Infrastructure and DevOps work
- `ui` — User interface components and enhancements

## Ticket Lifecycle

1. **Create** — Copy appropriate template, fill in sections
2. **Link to Epic** — If the ticket has a parent epic, add it to the epic's "Deliverables & Tickets" table
3. **In Progress** — Update Status to "In Progress"
4. **Complete** — Fill in "Implementation Notes" section, check off acceptance criteria, update Status to "✅ Complete"
5. **Update Epic** — Mark the ticket as ✅ Done in the parent epic's table
6. **Move** — Move completed ticket to `done/` folder

> ⚠️ **Important:** When creating a ticket with a Parent Epic, you MUST also add that ticket to the epic's "Deliverables & Tickets" table. The epic is the source of truth for tracking all related work.

## Status Updates (for long-running work)

For epics or tickets spanning multiple days, add dated status entries:

```markdown
### Status — 2025-11-19
- ✅ Component X completed: brief description
- ✅ Key decision made: description of choice and rationale
```

## Required vs Optional Sections

### Always Required
- Title and Status
- Parent Epic (for tickets, not epics)
- Objective
- Scope
- Acceptance Criteria

### Highly Recommended
- Deliverables
- Technical Notes (with code examples where applicable)
- Dependencies/References

> **Note on Implementation Guidance:** Code patterns and implementation suggestions in tickets are *starting points*, not rigid requirements. Implementers should adapt patterns as needed based on discovered requirements, existing codebase conventions, or better approaches found during development. Document any significant deviations in the Implementation Notes section.

### Fill on Completion
- Implementation Notes (files created, technical decisions, how to test, follow-ups)

## Automated Testing Requirements

All tickets that add or modify backend logic **must include automated tests**. This is enforced via the Acceptance Criteria.

### When Tests Are Required

| Change Type | Test Requirement |
|-------------|------------------|
| New service method | Unit test for the method |
| New API endpoint | Integration test for the endpoint |
| Permission/auth logic | Unit tests covering allow/deny cases |
| Bug fix | Regression test proving the fix |
| Refactoring | Verify existing tests still pass |

### Test Frameworks

- Use appropriate testing framework for your project
  - Location: `tests/` or `tests/**/*.py` (adjust path as needed)
  - Run: `pytest` or `python -m pytest` (adjust command as needed)

### Writing Test Requirements in Tickets

Include specific test scenarios in the **Scope** section:

```markdown
#### Tests Required
- `ServiceName.methodName()`:
  - Returns expected result for valid input
  - Throws NotFoundException for missing resource
  - Throws ForbiddenException for unauthorized user
```

And add to **Acceptance Criteria**:

```markdown
- [ ] Unit tests added for new methods
- [ ] All tests pass (run your project's test command)
```

---

## Tips for Writing Good Tickets

1. **Be specific** — Provide enough detail that someone unfamiliar with the area can understand and implement
2. **Include code examples** — Code interfaces, API contracts, and pseudocode help clarify intent
3. **Link related work** — Reference epics, dependencies, and related tickets
4. **Keep epics in sync** — When creating/completing a ticket, always update the parent epic's ticket table
5. **Define acceptance criteria upfront** — Use checkboxes so completion is measurable
6. **Document decisions** — When completing, explain key decisions made during implementation
7. **List files changed** — Helps future developers understand the scope of changes
8. **Require tests** — Every new method or endpoint should have test coverage specified
