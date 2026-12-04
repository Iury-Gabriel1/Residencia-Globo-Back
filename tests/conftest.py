import os
import asyncio
import gc
import time
from pathlib import Path

import pytest

os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///./test_teleprompter.db"
# Tests inject transcription functions; real weights are exercised in dedicated ASR tests.
os.environ["ASR_ENGINE"] = "faster-whisper"
os.environ["ASR_PRELOAD"] = "0"

from database import close_database


def unlink_test_database() -> None:
    for suffix in ("", "-wal", "-shm"):
        path = Path(f"test_teleprompter.db{suffix}")
        for _ in range(20):
            try:
                path.unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(0.05)


@pytest.fixture(autouse=True)
def close_test_database_connections():
    gc.collect()
    unlink_test_database()
    yield
    asyncio.run(close_database())
    gc.collect()
    unlink_test_database()
