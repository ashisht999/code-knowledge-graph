import dataclasses
import os

import pytest

from ckg.config import Settings
from ckg.db import DB

# Tests wipe the database, so they run against the separate test container
# (docker compose --profile test up -d neo4j-test), never the real one.
TEST_URI = os.environ.get("CKG_TEST_NEO4J_URI", "bolt://localhost:7688")
TEST_PASSWORD = os.environ.get("CKG_TEST_NEO4J_PASSWORD", "ckg-test-password")


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    return dataclasses.replace(
        Settings(),
        neo4j_uri=TEST_URI,
        neo4j_password=TEST_PASSWORD,
        neo4j_database=None,
        data_dir=tmp_path_factory.mktemp("data"),
        api_tokens={},
        default_user="dev-local",  # stands in for the machine's git config user.name
        run_worker=False,
        distill_enabled=False,
    )


@pytest.fixture(scope="session")
async def _db_session(settings):
    db = DB(settings)
    try:
        await db.init_schema()
    except Exception as e:
        await db.close()
        pytest.skip(f"Test Neo4j not reachable at {TEST_URI}: {e}")
    yield db
    await db.close()


@pytest.fixture
async def db(_db_session):
    await _db_session.run("MATCH (n) DETACH DELETE n")
    return _db_session
