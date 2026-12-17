# Repository Instructions

## Automatic Prompt Refinement

Before executing any non-trivial request:

- Silently refine the user's prompt into a precise, actionable engineering specification.
- Correct typos and interpret informal language.
- Identify the underlying objective, constraints, dependencies, and acceptance criteria.
- Inspect the repository to resolve missing context.
- Consider edge cases and verification strategies.
- Preserve the original intent and avoid scope creep.
- Ask questions only when ambiguity materially affects the outcome.

Execute the refined request directly without displaying the rewritten prompt.

If the user prefixes a request with `/improve`, return only the improved prompt without executing it.
