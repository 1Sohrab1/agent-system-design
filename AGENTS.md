# Persian Digital Design Tutor — Development Instructions

## Git safety

- Never execute `git add`.
- Never execute `git commit`.
- Never execute `git push`.
- Never modify Git history.
- Never stage files.
- `git status`, `git diff`, and `git log` are allowed.
- The user performs every commit manually.

## Development workflow

- Inspect existing code before changing it.
- Implement only the explicitly requested task.
- Prefer small, focused changes.
- Avoid unnecessary abstractions.
- Write tests for new functionality.
- Run relevant tests and quality checks.
- Never claim a test passed unless it actually ran successfully.
- Explain errors instead of hiding them.
- Report modified files and explain why they changed.
- Suggest one or more atomic commit messages after each completed logical task.
- Wait for user approval before moving to the next development phase.

## Architecture

- Keep modules independent and maintainable.
- Use type hints.
- Use `pathlib` for filesystem paths.
- Never use `eval` or `exec`.
- Never expose API secrets in logs.
- Do not introduce an agent framework without explicit approval.
- Keep retrieved document content separate from system instructions.
