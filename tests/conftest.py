import os
import asyncio
import gc
import time
from pathlib import Path

import pytest

from database import close_database

os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///./test_teleprompter.db"
# Tests inject transcription functions; real weights are exercised in dedicated ASR tests.
os.environ["ASR_ENGINE"] = "faster-whisper"
os.environ["ASR_PRELOAD"] = "0"


@pytest.fixture(autouse=True)
def close_test_database_connections():
    gc.collect()
    for _ in range(20):
        try:
            Path("test_teleprompter.db").unlink(missing_ok=True)
            break
        except PermissionError:
            time.sleep(0.05)
    yield
    asyncio.run(close_database())
    gc.collect()
    for _ in range(20):
        try:
            Path("test_teleprompter.db").unlink(missing_ok=True)
            break
        except PermissionError:
            time.sleep(0.05)
