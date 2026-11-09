# Code Knowledge Graph

Shared team memory of **why code is the way it is**, built from Claude Code sessions.

When you fix something with Claude Code, the reasoning (the goal, your corrections, the options tried and dropped, the trade-off you picked) normally disappears when the session ends. This project captures it into a shared Neo4j graph, links it to the files it explains, and gives it back to every developer's Claude through MCP and hooks.

- **Doesn't depend on tickets.** Intents (goals) and facts come from the chat. A ticket is only an optional link.
- **Never overwrites.** Every edit keeps the old version and its reason, and ended links stay as history.
- **Dropped-fact alerts.** If a goal drops a fact that a decision still rests on, the decision is flagged for review.
- **Drafts until approved.** Anything Claude writes is a draft until a person approves it. An unknown reason stays "unknown" and is never guessed.

## How it fits together

```
Claude Code ── hooks/ckg_hook.py ──▶ REST /api ─┐
     │          (edit events, save check, upload)│
     └──────── MCP /mcp (9 tools) ───────────────┤──▶ FastAPI app ──▶ Neo4j
                         browser ── /ui ─────────┘        │
                          optional backup distiller ◀─────┘  (needs ANTHROPIC_API_KEY)
```

### How knowledge gets written: Claude Code does it, no extra API key

1. Every edit is recorded by the `PostToolUse` hook.
2. When Claude is about to finish, the `Stop` hook asks the server whether this session edited files since its last save. If it did, the hook keeps Claude going **once** and hands it the rules plus what the graph already knows about those files.
3. Claude calls the `save_session_knowledge` MCP tool with the goal, facts, decisions, rejected options, dropped facts and a review of earlier decisions. It already knows its own reasoning, so it doesn't have to guess from a transcript. It runs on Claude Code's own model and plan.
4. The server stores it as drafts, with versions and dropped-fact alerts.

The hook never asks twice in a row (it checks `stop_hook_active`). Set `CKG_CAPTURE=0` to turn this step off.

**Backup distiller (optional).** If the server has `ANTHROPIC_API_KEY`, it also processes transcripts in the background. It handles sessions that ended before saving, and imported old sessions. It skips everything Claude already saved itself, so nothing is stored twice. Without a key, those sessions just stay as raw transcripts.

There are three layers:
1. **Raw** (`data/transcripts/`): the full transcript, scrubbed of secrets on the developer's machine and again on the server. It is never served to anyone else.
2. **Events**: which session edited which file, recorded on every edit without any LLM.
3. **Knowledge** (the graph): intents, facts, decisions, rejected options, notes and videos. This is the only layer other sessions read.

### Graph vocabulary

| Node | What it is |
|---|---|
| `Intent` | What the work is trying to do, versioned as it changes |
| `Fact` | A requirement, constraint, or a user correction ("don't do X because Y") |
| `Decision` | Chosen option, why (`stated` / `inferred` / `unknown`), evidence message ids |
| `Option` | Something considered and rejected, with why |
| `Code` | `repo:path` or `repo:path#symbol` |
| `Note` / `Media` | Free text, or a video/doc link with a timestamp |
| `Session` / `Change` | A Claude Code session, and the files it edited |

Links are a fixed list (`HAS_FACT`, `BECAUSE_OF`, `DEPENDS_ON`, `SUPERSEDES`, `REJECTED`, `IMPLEMENTS`, `CONFLICTS_WITH`, `ABOUT`, `CONTINUES`, `TRACKED_IN`, `RELATED_TO`, …), checked against which node kinds they may connect. Unknown types are rejected and logged as `ProposedLinkType` for review, so the graph doesn't fill up with synonyms.

## Quick start

Requirements: Docker, [uv](https://docs.astral.sh/uv/), Python 3.13.

```bash
docker compose up -d neo4j            # Neo4j on :7687, browser on :7474
uv sync
uv run ckg serve                      # API + MCP + UI on http://localhost:8765
# optional backup distiller: put ANTHROPIC_API_KEY in .env and run `uv run --env-file .env ckg serve`
```

Open **http://localhost:8765/ui/** to browse, search, edit (with a reason), approve drafts, add notes or videos, and review alerts.

### Connect Claude Code

**MCP tools.** Run this in each repo, or add it to the repo's `.mcp.json`:

```bash
claude mcp add --transport http code-knowledge-graph http://localhost:8765/mcp
# with auth: --header "Authorization: Bearer $CKG_TOKEN"
```

**Hooks** (capture plus context injection). Print the block and merge it into `~/.claude/settings.json` or the repo's `.claude/settings.json`:

```bash
python3 hooks/ckg_hook.py --print-config
```

The hook script uses only the standard library. It never blocks Claude: edit events time out after 0.8s, uploads run in a background process, and every failure is ignored. It reads `CKG_URL`, `CKG_TOKEN` and `CKG_USER` from the environment.

| Hook | What it does |
|---|---|
| `SessionStart` | Injects earlier work on this branch and decisions on files changed in the working tree |
| `PostToolUse` (Edit/Write) | Records the edit. On the first edit of a file in a session, shows Claude the decisions on it |
| `Stop` | If there are unsaved edits, asks Claude to save its knowledge (once). Otherwise uploads the transcript, at most every 10 minutes |
| `SessionEnd` | Final transcript upload (raw layer and backup distiller) |

### MCP tools

`get_context`, `why`, `history`, `search`, `record_decision`, `save_session_knowledge`, `add_note`, `link`, `feedback` (`used` / `wrong` / `outdated`).

## Command line

```bash
uv run ckg serve
uv run ckg ingest ~/.claude/projects/<project>/*.jsonl --repo github.com/org/name --repo-root /path/to/checkout
uv run ckg distill                    # distill everything waiting now (incl. sessions kept raw for lack of a key)
uv run ckg archive --months 6         # dry run; add --apply to archive
```

`ingest` backfills sessions you ran before installing the hooks.

`archive` uses mark and sweep. Anything reachable from live code, pinned, or used recently is kept. Everything else is archived, which hides it from search and context but never deletes it.

## Sharing with a team

1. Run the server where the team can reach it, with `CKG_HOST=0.0.0.0`.
2. Set `CKG_API_TOKENS="alice:<token>,bob:<token>"`. Without tokens the server runs in open dev mode and trusts the `X-CKG-User` header.
3. Each developer sets `CKG_URL` and `CKG_TOKEN`, and adds the MCP server and hooks.

## Development

```bash
docker compose --profile test up -d neo4j-test   # throwaway DB on :7688 (tests wipe it)
uv run pytest
```

Tests never touch the real database. The distiller is tested with a fake Claude client, so the suite needs no API key.

## Not built yet

- Commit and PR links (a git hook that adds `Change` nodes for commits and marks deleted files as `Code.deleted`).
- Semantic search (Neo4j vector index plus embeddings). Search is full-text for now.
- Per-team separation and roles. Today it is one team per server.
- Tree-sitter symbol anchors. Edits are tracked per file, and symbols come from the distiller or `record_decision`.
