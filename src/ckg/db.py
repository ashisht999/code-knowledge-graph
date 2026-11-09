from __future__ import annotations

from typing import Any

from neo4j import AsyncGraphDatabase, NotificationMinimumSeverity, RoutingControl

from .config import Settings

SCHEMA = [
    "CREATE CONSTRAINT node_id IF NOT EXISTS FOR (n:Node) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT version_id IF NOT EXISTS FOR (v:Version) REQUIRE v.id IS UNIQUE",
    "CREATE INDEX code_path IF NOT EXISTS FOR (c:Code) ON (c.path)",
    "CREATE INDEX session_branch IF NOT EXISTS FOR (s:Session) ON (s.repo, s.branch)",
    "CREATE INDEX session_status IF NOT EXISTS FOR (s:Session) ON (s.status)",
    "CREATE INDEX node_kind IF NOT EXISTS FOR (n:Node) ON (n.kind)",
    "CREATE FULLTEXT INDEX node_text IF NOT EXISTS FOR (n:Node) ON EACH [n.title, n.body]",
]


class DB:
    def __init__(self, settings: Settings):
        self.driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
            # Optional properties (symbol, url, ...) are often absent; the server
            # warns about each one, which floods the logs.
            notifications_min_severity=NotificationMinimumSeverity.OFF,
        )
        self.database = settings.neo4j_database
        self.embed_dim = settings.embed_dim

    async def run(self, query: str, params: dict[str, Any] | None = None, *, read: bool = False) -> list[dict]:
        records, _, _ = await self.driver.execute_query(
            query,
            params or {},
            routing_=RoutingControl.READ if read else RoutingControl.WRITE,
            database_=self.database,
        )
        return [r.data() for r in records]

    async def one(self, query: str, params: dict[str, Any] | None = None, *, read: bool = False) -> dict | None:
        rows = await self.run(query, params, read=read)
        return rows[0] if rows else None

    async def init_schema(self) -> None:
        await self.driver.verify_connectivity()
        for stmt in SCHEMA:
            await self.run(stmt)
        await self.run(
            "CREATE VECTOR INDEX node_embedding IF NOT EXISTS FOR (n:Node) ON (n.embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(self.embed_dim)}, "
            "`vector.similarity_function`: 'cosine'}}"
        )

    async def close(self) -> None:
        await self.driver.close()
