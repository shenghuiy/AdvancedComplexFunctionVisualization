# Gemini Agent Instructions

## Git & GitHub Workflow

- Always use a lightweight subagent (`flash_lite`) for routine Git and GitHub tasks (staging, committing, pushing branches, and creating, editing, or commenting on pull requests).
- Reuse an existing active lightweight subagent in the current conversation instead of launching a new one.
- Do **not** delegate merge conflict resolution or other difficult/non-trivial Git operations (such as complex rebases, history rewrites, or resolving code conflicts) to a lightweight subagent; handle those directly in the main agent.
- Keep pull requests narrowly scoped to the requested task, following `.githooks/pre-push`.
