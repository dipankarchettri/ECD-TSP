"""Matrix cache — SQLite / parquet. Stub."""
from __future__ import annotations


class MatrixCache:
    def get(self, key):
        raise NotImplementedError

    def put(self, key, value):
        raise NotImplementedError
