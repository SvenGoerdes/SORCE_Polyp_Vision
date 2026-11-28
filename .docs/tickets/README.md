# Tickets (`.docs/tickets/`)

This folder tracks features, refactors, experiments, and bugfixes to implement in **SORCE Polyp Vision**. It is designed to support **parallel Orca worktrees** cleanly.

## Naming Convention

Use zero-padded sequential IDs with a short kebab-case slug:

```text
.docs/tickets/
├── README.md
├── _template.md
├── 0001-field-review-web-ui.md
├── 0002-batch-csv-export.md
└── ...
```

## Ticket Lifecycle & Statuses

Every ticket has YAML frontmatter with a `status` field:
- `backlog` — Ready to pick up (or awaiting prioritization).
- `in-progress` — Actively being worked on in an Orca worktree (record `branch:` in frontmatter).
- `review` — Implemented and verified locally; awaiting human review/merge.
- `done` — Merged and verified.

## Parallel Worktree Rules

1. **One ticket per worktree/branch** so parallel agents don't create merge conflicts.
2. **Keep ticket scope tight:** If a ticket feels larger than 1–2 PRs, split it into smaller tickets with explicit `depends_on` references.
3. **Never delete finished tickets** unless pruning; moving `status: done` preserves project history and verification evidence inside the memory layer.
4. **Creating a new ticket:** Copy [`_template.md`](_template.md) to `NNNN-short-slug.md` using the next available number.
