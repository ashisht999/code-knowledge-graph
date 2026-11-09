# Code Knowledge Graph

Shared team memory of **why code is the way it is**, built from Claude Code sessions.

When you fix something with Claude Code, the reasoning (the goal, your corrections, the options tried and dropped, the trade-off you picked) normally disappears when the session ends. This project captures it into a shared Neo4j graph, links it to the files it explains, and gives it back to every developer's Claude through MCP and hooks.

- **Doesn't depend on tickets.** Intents (goals) and facts come from the chat. A ticket is only an optional link.
- **Never overwrites.** Every edit keeps the old version and its reason, and ended links stay as history.
- **Dropped-fact alerts.** If a goal drops a fact that a decision still rests on, the decision is flagged for review.
- **Drafts until approved.** Anything Claude writes is a draft until a person approves it. An unknown reason stays "unknown" and is never guessed.
- **Ask in plain words (graph RAG).** Questions are searched by meaning and by words, then the search follows the graph's links to pull in the reasons, rejected options and goal history. The model is small and local: no API key.

## How it fits together

```
Claude Code ── hooks/ckg_hook.py ──▶ REST /api ─┐
     │          (edit events, save check, upload)│
     └──────── MCP /mcp (10 tools) ──────────────┤──▶ FastAPI app ──▶ Neo4j (graph + vector index)
                         browser ── /ui ─────────┘        │
                     local embedding model (server only) ◀┤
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

### Who wrote what

Every goal, fact, decision, rejected option and note records:
- **Who created it and when**, and whether a person wrote it (`source: human`) or Claude wrote it in that person's session (`source: agent`).
- **Who changed it**: each version stores who changed it, when, and why.
- **Who added or ended each link**, who approved a draft, and who flagged something.

Answers (`ask`, `why`, `get_context`, `history`) and the viewer show this as one line, for example:
`by: written by Claude in Ashish's session, 2026-11-09; last changed by Priya, 2026-11-10: limit removed; approved by Lead`

Names come from **git**: the same name git puts on your commits, so they match `git log` and `git blame`. That's `git config user.name` if you set it; otherwise git falls back to your computer account's full name.
- The hooks read it on the developer's machine.
- MCP calls and viewer edits that don't name a person are credited to the git name of the machine the server runs on. That's the right person when the server runs on your own machine.
- On a shared server, give each person a token (`CKG_API_TOKENS`). The token then decides who they are, and names sent in requests are ignored.

### Asking questions (graph RAG)

Ask Claude a question in a session, like "why don't we use a message queue here?". Claude calls the `ask` MCP tool, or you can type the question into the viewer's **Ask** box:

1. **Find starting points** by meaning (a vector index over every goal, fact, decision, rejected option and note) and by words. A word match only counts if it contains *every* meaningful word of the question, so one shared word ("message") can't push aside a real match.
2. **Follow links** from those starting points: the decision a rejected option belongs to, decisions that rest on a fact, what a note is about, and a goal's versions and dropped facts.
3. **Return one connected answer pack.** Claude in your session writes the answer from it. No other model is called.

The embedding model is [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (67 MB), run on the CPU with `fastembed`:
- **Only the running server loads it**, in the background at startup. Hooks and CLI commands never load it.
- The first start downloads it into `data/models/`; after that it loads in about a second.
- New and edited nodes are embedded within about 5 seconds.
- Until the model is ready, or if it can't load, search falls back to words only. `GET /api/status` shows which mode is active.

**Ask full questions.** The model is small: "do we depend on jira tickets?" works well, but the bare words "jira issues" don't. When Claude calls `ask` it adds a few rephrasings in other words (`"tickets"`, `"issue tracker"`), and each one is searched and the results merged. In the viewer, type a whole sentence.

## Quick start

Requirements: Docker, [uv](https://docs.astral.sh/uv/), Python 3.13.

```bash
docker compose up -d neo4j            # Neo4j on :7687, browser on :7474
uv sync
uv run ckg serve                      # API + MCP + UI on http://localhost:8765
# optional backup distiller: put ANTHROPIC_API_KEY in .env and run `uv run --env-file .env ckg serve`
```

Open **http://localhost:8765/ui/** to ask questions, browse, edit (with a reason), approve drafts, add notes or videos, and review alerts.

The server must be running for anything to be captured or answered. If it's off, the hooks stay silent and Claude works normally. To keep it running after you close the terminal:

```bash
nohup uv run --env-file .env ckg serve >> data/server.log 2>&1 & echo $! > data/server.pid
kill $(cat data/server.pid)           # to stop it
```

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

The hook script uses only the standard library. It never blocks Claude: edit events time out after 0.8s, uploads run in a background process, and every failure is ignored. It reads `CKG_URL` and `CKG_TOKEN` from the environment, and credits work to the name git puts on your commits.

| Hook | What it does |
|---|---|
| `SessionStart` | Injects earlier work on this branch and decisions on files changed in the working tree |
| `PostToolUse` (Edit/Write) | Records the edit. On the first edit of a file in a session, shows Claude the decisions on it |
| `Stop` | If there are unsaved edits, asks Claude to save its knowledge (once). Otherwise uploads the transcript, at most every 10 minutes |
| `SessionEnd` | Final transcript upload (raw layer and backup distiller) |

### MCP tools

| Tool | Use it to |
|---|---|
| `ask` | Answer a question in plain words (graph RAG), with optional `rephrasings` |
| `get_context`, `why` | Get decisions and goal history for a file, before changing it |
| `history` | See every version of a node and every link, including ended ones |
| `search` | List matching nodes (by meaning and words) |
| `record_decision`, `save_session_knowledge` | Write knowledge (saved as drafts) |
| `add_note`, `link`, `feedback` | Attach notes or videos, connect nodes, report `used` / `wrong` / `outdated` |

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

Tests never touch the real database. The distiller is tested with a fake Claude client and search with a fake embedder, so the suite needs no API key and downloads no model. To also check the real model's answers on sample questions, run:

```bash
CKG_TEST_REAL_MODEL=1 uv run pytest tests/test_semantic.py
```

## Not built yet

- Commit and PR links (a git hook that adds `Change` nodes for commits and marks deleted files as `Code.deleted`).
- Per-team separation and roles. Today it is one team per server.
- Tree-sitter symbol anchors. Edits are tracked per file, and symbols come from the distiller or `record_decision`.
