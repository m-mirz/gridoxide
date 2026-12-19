# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor and others) working in this repository.

## Where explanations go

Each kind of explanation has one place:

| What | Where |
|---|---|
| What changed: the bug found, what was wrong before, what was tried, how the work went | The commit message or pull request description |
| Why the code does something in a certain way | A comment in the code, next to it |
| The theory: concepts, equations, assumptions, limits, how to use it | Markdown in `docs/src/` |

The docs and the code comments describe how things are now. Leave out phrases like "used to", "no
longer", "this was a bug", "an earlier version", "now fixed" and "found while building". When a bug
taught something that still holds, state that as a property of the method ("a split step length breaks
a quadratic program") and leave the story to the commit message.

Validation results belong in the docs as they stand: what was compared, how closely it agrees, and what
explains the rest. When a number is measured again, replace it; do not keep the old one beside it.
