"""Unit tests for test_temperature_zero helpers and DB logic.

These run without an API key — no network calls required.
"""

import sqlite3
import textwrap

import pytest

# Import the module under test
import test_temperature_zero as tz


# ---------------------------------------------------------------------------
# fingerprint
# ---------------------------------------------------------------------------

class TestFingerprint:

    def test_deterministic(self):
        assert tz.fingerprint("hello") == tz.fingerprint("hello")

    def test_different_inputs_differ(self):
        assert tz.fingerprint("hello") != tz.fingerprint("world")

    def test_returns_hex_string(self):
        h = tz.fingerprint("test")
        assert len(h) == 64  # sha256 hex length
        assert all(c in "0123456789abcdef" for c in h)

    def test_empty_string(self):
        h = tz.fingerprint("")
        assert isinstance(h, str) and len(h) == 64


# ---------------------------------------------------------------------------
# _init_db
# ---------------------------------------------------------------------------

class TestInitDb:

    def test_creates_tables(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        conn = tz._init_db(db_path)

        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}

        assert "test_runs" in tables
        assert "api_calls" in tables
        conn.close()

    def test_idempotent(self, tmp_path):
        """Calling _init_db twice on the same file should not error."""
        db_path = str(tmp_path / "test.db")
        conn1 = tz._init_db(db_path)
        conn1.close()
        conn2 = tz._init_db(db_path)
        conn2.close()

    def test_test_runs_columns(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        conn = tz._init_db(db_path)
        cursor = conn.execute("PRAGMA table_info(test_runs)")
        columns = {row[1] for row in cursor.fetchall()}
        expected = {
            "run_id", "started_at", "model", "temperature", "repeats",
            "test_name", "passed", "unique_count", "finished_at",
        }
        assert columns == expected
        conn.close()

    def test_api_calls_columns(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        conn = tz._init_db(db_path)
        cursor = conn.execute("PRAGMA table_info(api_calls)")
        columns = {row[1] for row in cursor.fetchall()}
        expected = {
            "id", "run_id", "call_index", "prompt", "system_prompt",
            "max_tokens", "temperature", "response_text", "response_hash",
            "latency_ms", "created_at",
        }
        assert columns == expected
        conn.close()


# ---------------------------------------------------------------------------
# RunLogger
# ---------------------------------------------------------------------------

@pytest.fixture
def db_conn(tmp_path):
    """Yield a fresh in-memory-like DB connection with tables created."""
    db_path = str(tmp_path / "test.db")
    conn = tz._init_db(db_path)
    yield conn
    conn.close()


class TestRunLogger:

    def test_log_call_inserts_row(self, db_conn):
        logger = tz.RunLogger(db_conn, "test-model", 0, 3, "my_test")
        logger.log_call(0, "prompt text", "response text", 123.4)

        rows = db_conn.execute("SELECT * FROM api_calls").fetchall()
        assert len(rows) == 1

    def test_log_call_stores_correct_data(self, db_conn):
        db_conn.row_factory = sqlite3.Row
        logger = tz.RunLogger(db_conn, "test-model", 0, 3, "my_test")
        logger.log_call(
            2, "what is 1+1", "2", 55.5,
            system="be helpful", max_tokens=100,
        )

        row = db_conn.execute("SELECT * FROM api_calls").fetchone()
        assert row["run_id"] == logger.run_id
        assert row["call_index"] == 2
        assert row["prompt"] == "what is 1+1"
        assert row["system_prompt"] == "be helpful"
        assert row["max_tokens"] == 100
        assert row["temperature"] == 0
        assert row["response_text"] == "2"
        assert row["response_hash"] == tz.fingerprint("2")
        assert row["latency_ms"] == pytest.approx(55.5)

    def test_log_call_temperature_from_logger(self, db_conn):
        """Temperature in api_calls comes from the RunLogger, not a default."""
        db_conn.row_factory = sqlite3.Row
        logger = tz.RunLogger(db_conn, "model", 0.7, 1, "test")
        logger.log_call(0, "hi", "hello", 10.0)

        row = db_conn.execute("SELECT temperature FROM api_calls").fetchone()
        assert row["temperature"] == pytest.approx(0.7)

    def test_finish_inserts_run(self, db_conn):
        db_conn.row_factory = sqlite3.Row
        logger = tz.RunLogger(db_conn, "test-model", 0, 5, "my_test")
        logger.finish(passed=True, unique_count=1)

        row = db_conn.execute("SELECT * FROM test_runs").fetchone()
        assert row["run_id"] == logger.run_id
        assert row["model"] == "test-model"
        assert row["temperature"] == 0
        assert row["repeats"] == 5
        assert row["test_name"] == "my_test"
        assert row["passed"] == 1
        assert row["unique_count"] == 1
        assert row["finished_at"] is not None

    def test_finish_records_failure(self, db_conn):
        db_conn.row_factory = sqlite3.Row
        logger = tz.RunLogger(db_conn, "model", 0, 3, "fail_test")
        logger.finish(passed=False, unique_count=3)

        row = db_conn.execute("SELECT * FROM test_runs").fetchone()
        assert row["passed"] == 0
        assert row["unique_count"] == 3

    def test_multiple_calls_same_run(self, db_conn):
        logger = tz.RunLogger(db_conn, "model", 0, 3, "test")
        for i in range(3):
            logger.log_call(i, "prompt", f"response_{i}", float(i * 10))

        count = db_conn.execute(
            "SELECT COUNT(*) FROM api_calls WHERE run_id = ?",
            (logger.run_id,),
        ).fetchone()[0]
        assert count == 3

    def test_unique_run_ids(self, db_conn):
        logger1 = tz.RunLogger(db_conn, "model", 0, 1, "test")
        logger2 = tz.RunLogger(db_conn, "model", 0, 1, "test")
        assert logger1.run_id != logger2.run_id


# ---------------------------------------------------------------------------
# CLI output functions (_print_runs, _print_calls)
# ---------------------------------------------------------------------------

class TestPrintRuns:

    def test_empty_db(self, tmp_path, capsys):
        db_path = str(tmp_path / "test.db")
        conn = tz._init_db(db_path)
        conn.close()

        tz._print_runs(db_path)
        assert "No test runs recorded yet." in capsys.readouterr().out

    def test_with_data(self, tmp_path, capsys):
        db_path = str(tmp_path / "test.db")
        conn = tz._init_db(db_path)
        logger = tz.RunLogger(conn, "claude-test", 0, 5, "math_test")
        logger.finish(passed=True, unique_count=1)
        conn.close()

        tz._print_runs(db_path)
        out = capsys.readouterr().out
        assert "claude-test" in out
        assert "math_test" in out
        assert "PASS" in out
        assert "Total runs: 1" in out


class TestPrintCalls:

    def test_empty_db(self, tmp_path, capsys):
        db_path = str(tmp_path / "test.db")
        conn = tz._init_db(db_path)
        conn.close()

        tz._print_calls(db_path)
        assert "No API calls recorded" in capsys.readouterr().out

    def test_with_data(self, tmp_path, capsys):
        db_path = str(tmp_path / "test.db")
        conn = tz._init_db(db_path)
        logger = tz.RunLogger(conn, "model", 0, 1, "test")
        logger.log_call(0, "hello?", "hi there", 42.0)
        conn.close()

        tz._print_calls(db_path)
        out = capsys.readouterr().out
        assert "hello?" in out
        assert "hi there" in out

    def test_filter_by_run_id(self, tmp_path, capsys):
        db_path = str(tmp_path / "test.db")
        conn = tz._init_db(db_path)
        logger1 = tz.RunLogger(conn, "model", 0, 1, "test1")
        logger1.log_call(0, "prompt1", "resp1", 10.0)
        logger2 = tz.RunLogger(conn, "model", 0, 1, "test2")
        logger2.log_call(0, "prompt2", "resp2", 20.0)
        conn.close()

        tz._print_calls(db_path, run_id=logger1.run_id)
        out = capsys.readouterr().out
        assert "prompt1" in out
        assert "prompt2" not in out


# ---------------------------------------------------------------------------
# TEMPERATURE constant
# ---------------------------------------------------------------------------

def test_temperature_is_zero():
    assert tz.TEMPERATURE == 0
