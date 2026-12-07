## Ticket: [Tech Debt Title]

<!--
TEMPLATE INSTRUCTIONS:
- Use for refactoring, code cleanup, performance improvements
- Document the current state and why it's problematic
- Explain the improved state clearly
- ⚠️ If this ticket has a Parent Epic, ADD IT to the epic's "Deliverables & Tickets" table!
-->

**Parent Epic:** `epic_<name>.md` | None (Tech Debt)  
**Status:** Planned | In Progress | ✅ Complete  
**Priority:** Critical | High | Medium | Low

### Objective
<!-- 1-2 sentences: What are we improving and why? -->


### Background
<!-- Context: Why does this tech debt exist? -->


### Current State (Problem)

```python
# Current problematic code pattern
```

**Issues with current approach:**
1. Issue 1 — Why it's problematic
2. Issue 2 — Why it's problematic

### Proposed Solution

1. **Change 1**
   - Description of improvement
   ```python
   # Improved code pattern
   ```

2. **Change 2**
   - Description of improvement

### Affected Files
- `path/to/file.py` — What change is needed
- `path/to/module.py` — What change is needed

### Acceptance Criteria
- [ ] Current problematic pattern is removed
- [ ] New pattern is implemented in all affected files
- [ ] No functional regressions (list specific behaviors to verify)
- [ ] Code passes linting and type checks
- [ ] All existing tests pass (run your project's test command)
- [ ] New tests added for any new methods/logic

### Testing Plan ⚠️ Required

<!-- How to verify the refactoring didn't break anything -->

**Automated Tests:**
- Existing tests to verify: run your project's test command
- New tests required (if adding new methods):
  - `ServiceName.method_name()` — test scenarios

**Manual Verification:**
- Areas to test manually (if needed)

### Out of Scope
<!-- What we're NOT fixing in this ticket -->
- Item 1

### References
- Related docs: [Link](url)
- Original implementation: `ticket_<name>.md`

---

## Implementation Notes

<!-- Fill this section when complete -->

### Summary
<!-- What was actually changed? -->


### Files Changed
- `path/to/file.py` — Description of change

### How to Verify
- Manual testing performed: description
- Tests run: which ones

### Follow-up Work
<!-- Any additional tech debt discovered? -->
| Item | Description | Priority |
|------|-------------|----------|
| Item 1 | Description | High/Med/Low |
