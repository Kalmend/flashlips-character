## Ticket: [Feature Title]

<!--
TEMPLATE INSTRUCTIONS:
- Use for new features or enhancements to existing features
- Be specific enough that someone unfamiliar can implement
- Include code examples for interfaces, APIs, and key logic
- ⚠️ If this ticket has a Parent Epic, ADD IT to the epic's "Deliverables & Tickets" table!
-->

**Parent Epic:** `epic_<name>.md` | None  
**Status:** Planned | In Progress | ✅ Complete

### Objective
<!-- 1-2 sentences: What are we building and why? -->


### Background
<!-- Optional: Context that helps understand the problem/motivation -->


### Scope
<!-- Numbered list of specific work items with implementation details -->

1. **Component/Feature Name**
   - Description of what needs to be built
   - Sub-items with specifics
   
   ```python
   # Include class definitions, API contracts, or pseudocode
   class Example:
       def __init__(self, id: str, name: str):
           self.id = id
           self.name = name
   ```

2. **Another Component**
   - Description
   - Key implementation notes

3. **API Endpoints** (if applicable)
   - `GET /api/resource` — Description
   - `POST /api/resource` — Description
   - `PATCH /api/resource/:id` — Description

4. **Database Changes** (if applicable)
   - Collection/table name
   - Schema definition
   - Indexes needed

5. **Automated Tests** ⚠️ Required
   <!-- List specific test scenarios - implementing agent must write at least the listed tests if possible.-->
   - `ServiceName.methodName()`:
     - Test case 1 (e.g., "returns expected result for valid input")
     - Test case 2 (e.g., "throws NotFoundException for missing resource")
     - Test case 3 (e.g., "throws ForbiddenException for unauthorized user")
   - Integration test for new endpoints (if applicable)

### Out of Scope
<!-- Optional: Explicitly list what's NOT included -->
- Item 1
- Item 2

### Deliverables
<!-- List of artifacts produced by this ticket -->
- `path/to/file.py` — Description
- `path/to/module.py` — Description
- Migration script
- Unit tests

### Acceptance Criteria
<!-- Checkboxes that define "done" — be specific and measurable -->
- [ ] Criterion 1 (e.g., "GET /api/resource returns list of items")
- [ ] Criterion 2 (e.g., "Function returns expected result for valid input")
- [ ] Criterion 3 (e.g., "Non-owner cannot modify resource (403)")
- [ ] Criterion 4 (e.g., "Event emitted on create/update")
- [ ] Automated tests added for new methods/endpoints
- [ ] All tests pass (run your project's test command)

### Technical Notes
<!-- Implementation guidance, code patterns, gotchas -->

**Suggested Pattern** *(adapt as needed)*
```python
# Example implementation showing a possible approach
async def example_function(param: str) -> Result:
    # Key logic here
    pass
```

**Important Considerations**
- Note 1 about implementation
- Note 2 about edge cases

### Dependencies
<!-- What must be completed before this ticket -->
- `ticket_<name>.md` — Why it's needed
- External system/API dependency

### References
<!-- Related documents and resources -->
- `epic_<name>.md`
- Related ticket: `ticket_<name>.md`
- External docs: [Description](url)

---

## Implementation Notes

<!-- Fill this section when the ticket is complete -->

### Files Created

```
src/feature/
├── feature.py                 # Main module
├── helpers.py                 # Supporting functions
└── models.py                  # Data models

tests/feature/
└── test_feature.py            # Unit tests (X tests)
```

### Technical Decisions
<!-- Decisions made during implementation that weren't in the original spec -->
1. **Decision 1**: What was chosen and why
2. **Decision 2**: What was chosen and why

### How to Test

1. Set up the environment: `python -m venv venv && source venv/bin/activate` (adjust as needed)
2. Install dependencies: `pip install -r requirements.txt` (adjust as needed)
3. Run the application: `python main.py` or equivalent (adjust command as needed)
4. Test the following:
   - Step 1
   - Step 2
   - Verify behavior X

### Acceptance Criteria Status
<!-- Check off each criterion as completed -->
- [x] Criterion 1
- [x] Criterion 2

### Follow-up Work
<!-- New tickets or issues identified during implementation -->
| Ticket | Description | Priority |
|--------|-------------|----------|
| `ticket_<name>.md` | What it addresses | High/Medium/Low |
