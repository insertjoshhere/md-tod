"""
LocalTable — thin SQLite wrapper providing DynamoDB-style PK/SK composite key access.

Schema: (pk TEXT, sk TEXT, data TEXT, PRIMARY KEY (pk, sk))
"""

from __future__ import annotations

import json
import sqlite3


class LocalTable:
    """
    A thin SQLite-backed key-value store with composite (pk, sk) keys.

    Attributes are serialized as JSON into a single ``data`` column.
    The ``pk`` and ``sk`` keys are always injected back into returned dicts.
    """

    def __init__(self, table_name: str, db_path: str = ":memory:") -> None:
        """
        Initialize the table, creating it if it does not already exist.

        Args:
            table_name: Name of the SQLite table to create/use.
            db_path: Path to the SQLite database file, or ``:memory:`` for an
                     in-memory database (default).
        """
        self._table_name = table_name
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            f"CREATE TABLE IF NOT EXISTS {self._table_name} "
            "(pk TEXT NOT NULL, sk TEXT NOT NULL, data TEXT NOT NULL, "
            "PRIMARY KEY (pk, sk))"
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def put_item(self, pk: str, sk: str, **attrs) -> None:
        """
        Insert or replace a row.

        ``pk`` and ``sk`` keys present in ``attrs`` are stripped before
        serialization to prevent silent data corruption.  Callers that
        accidentally pass ``pk`` or ``sk`` as keyword arguments will have
        those values silently discarded; the composite key values come
        exclusively from the positional ``pk`` and ``sk`` parameters.

        Args:
            pk: Partition key.
            sk: Sort key.
            **attrs: Arbitrary attributes to store; serialized as JSON.
                     Any ``pk`` or ``sk`` keys are stripped before storage.
        """
        # Strip pk/sk from attrs to avoid silent data corruption.
        # Note: Python prevents callers from passing pk/sk both as positional
        # args and as keyword args in **attrs simultaneously (TypeError), so
        # this stripping only applies when attrs is built programmatically
        # (e.g. via dict unpacking) and happens to contain those keys.
        clean_attrs = {k: v for k, v in attrs.items() if k not in ("pk", "sk")}
        data = json.dumps(clean_attrs)
        self._conn.execute(
            f"INSERT OR REPLACE INTO {self._table_name} (pk, sk, data) VALUES (?, ?, ?)",
            (pk, sk, data),
        )
        self._conn.commit()

    def delete_item(self, pk: str, sk: str) -> None:
        """
        Delete the row with the given (pk, sk) composite key.

        Completes silently if the row does not exist (no-op).

        Args:
            pk: Partition key.
            sk: Sort key.
        """
        self._conn.execute(
            f"DELETE FROM {self._table_name} WHERE pk = ? AND sk = ?",
            (pk, sk),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_item(self, pk: str, sk: str) -> dict | None:
        """
        Return the deserialized dict for the exact (pk, sk) pair, or ``None``
        if no such row exists.

        ``pk`` and ``sk`` are injected into the returned dict.

        Args:
            pk: Partition key.
            sk: Sort key.

        Returns:
            Dict with all stored attributes plus ``pk`` and ``sk``, or ``None``.

        Raises:
            ValueError: If the stored ``data`` column contains malformed JSON.
        """
        cursor = self._conn.execute(
            f"SELECT pk, sk, data FROM {self._table_name} WHERE pk = ? AND sk = ?",
            (pk, sk),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._deserialize_row(row)

    def query(self, pk: str, sk_prefix: str) -> list[dict]:
        """
        Return all rows where ``pk`` matches exactly and ``sk`` starts with
        ``sk_prefix``, ordered by ``sk`` ascending.

        ``pk`` and ``sk`` are injected into each returned dict.

        Args:
            pk: Partition key (exact match).
            sk_prefix: Sort key prefix for the LIKE scan.

        Returns:
            List of dicts, each with all stored attributes plus ``pk`` and ``sk``.

        Raises:
            ValueError: If any row's ``data`` column contains malformed JSON.
        """
        cursor = self._conn.execute(
            f"SELECT pk, sk, data FROM {self._table_name} "
            "WHERE pk = ? AND sk LIKE ? || '%' "
            "ORDER BY sk ASC",
            (pk, sk_prefix),
        )
        rows = cursor.fetchall()
        return [self._deserialize_row(row) for row in rows]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _deserialize_row(self, row: tuple) -> dict:
        """
        Deserialize a (pk, sk, data) row tuple into a dict.

        Raises:
            ValueError: If ``data`` is not valid JSON.
        """
        row_pk, row_sk, data = row
        try:
            attrs = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON in LocalTable row (pk={row_pk!r}, sk={row_sk!r}): {exc}"
            ) from exc
        # Inject pk and sk into the returned dict
        attrs["pk"] = row_pk
        attrs["sk"] = row_sk
        return attrs
