---
name: browser-testing
description: >-
  Run self-contained headless browser verification for web UIs and apps in parallel
  Orca worktrees using Playwright MCP (@playwright/mcp) or the token-efficient
  @playwright/cli fallback. Use whenever implementing, debugging, or QA-testing
  frontend or full-stack features.
---

# Browser Self-Testing Skill (Orca Parallel Worktrees)

Use this runbook whenever you (or a QA subagent) verify a web application or UI change in this repository.

## 1. Choose the Right Driver

- **Playwright MCP (`playwright` server):** Best for interactive exploration, inspecting accessibility trees, clicking/typing through flows, and reading browser console/network logs directly via MCP tools.
  - Already configured repo-locally with `--headless --isolated` in `.agents/plugins/playwright/mcp_config.json` (Antigravity) and `.mcp.json` (Claude Code).
  - If launching a custom Antigravity subagent via `define_subagent`, make sure `EnableMCPTools: true` and `EnableWriteTools: true` are set (or use the `self` subagent).
- **`@playwright/cli` (`playwright-cli`):** Best when you want **~4× lower token usage** or are running inside a shell-only subagent without MCP enabled.

## 2. Port Isolation (Mandatory in Parallel Worktrees)

Multiple Orca worktrees may run dev servers at the same time. **Never hardcode a busy default port.** Pick a free ephemeral port before starting the app:

```bash
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
echo "Using isolated port: $PORT"
```

Start your app bound to `127.0.0.1:$PORT` (as a daemon/background process), wait until HTTP responds, run Playwright against `http://127.0.0.1:$PORT`, and **always terminate the server** when done.

## 3. Verification Checklist (Playwright MCP)

1. Navigate to `http://127.0.0.1:$PORT`.
2. Capture an accessibility snapshot to inspect rendered controls and text.
3. Exercise every acceptance-criterion user flow (uploads, forms, filters, navigation, error states).
4. Inspect browser console messages and network requests:
   - Fail the check on any uncaught JS exception or unexpected HTTP `4xx`/`5xx`.
5. Take screenshots only when layout/visual appearance needs inspection (save scratch screenshots outside tracked directories or clean them up before committing).

## 4. Token-Efficient Fallback (`@playwright/cli`)

If `playwright-cli` is installed (or via `npx -y @playwright/cli@latest`):

```bash
# Open page headless and inspect compact accessibility refs (e1, e2, ...)
playwright-cli open "http://127.0.0.1:$PORT"
playwright-cli snapshot

# Interact using refs returned by snapshot
playwright-cli click e12
playwright-cli fill e14 "example input"
playwright-cli snapshot

# Optional visual artifact saved to disk (does not bloat context window)
playwright-cli screenshot /tmp/verify-flow.png
```

## 5. Teardown & Reporting

- Stop the background dev server you launched.
- Report concrete evidence back to the orchestrator / ticket:
  - Command & port used
  - Flows tested (pass/fail)
  - Console/network error count
  - Any regressions or follow-ups discovered
