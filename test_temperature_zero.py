"""
Test: Claude API temperature=0 determinism.

Sends the same prompt N times with temperature=0 and checks whether
all responses are identical (or near-identical).

All API calls and results are logged to a SQLite database
(default: temperature_zero_results.db).

Usage:
    pytest test_temperature_zero.py -v
    pytest test_temperature_zero.py -v -k test_temperature_zero --repeats=5
    pytest test_temperature_zero.py -v --model=claude-sonnet-4-20250514
    pytest test_temperature_zero.py -v --db=my_results.db

Environment:
    ANTHROPIC_API_KEY  – required
"""

import argparse as _argparse
import hashlib
import os
import sqlite3
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone

import anthropic
import pytest


# ---------------------------------------------------------------------------
# CLI options
# ---------------------------------------------------------------------------

def pytest_addoption(parser):
    parser.addoption(
        "--repeats",
        type=int,
        default=5,
        help="Number of times to repeat each prompt (default: 5)",
    )
    parser.addoption(
        "--model",
        type=str,
        default="claude-sonnet-4-20250514",
        help="Model to test (default: claude-sonnet-4-20250514)",
    )
    parser.addoption(
        "--db",
        type=str,
        default="temperature_zero_results.db",
        help="SQLite database path for logging results (default: temperature_zero_results.db)",
    )


@pytest.fixture
def repeats(request):
    return request.config.getoption("--repeats")


@pytest.fixture
def model(request):
    return request.config.getoption("--model")


@pytest.fixture
def client():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        pytest.skip("ANTHROPIC_API_KEY not set")
    return anthropic.Anthropic(api_key=api_key)


# ---------------------------------------------------------------------------
# SQLite logging
# ---------------------------------------------------------------------------

def _init_db(path):
    """Create tables if they don't exist."""
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS test_runs (
            run_id        TEXT PRIMARY KEY,
            started_at    TEXT NOT NULL,
            model         TEXT NOT NULL,
            temperature   REAL NOT NULL,
            repeats       INTEGER NOT NULL,
            test_name     TEXT NOT NULL,
            passed        INTEGER,          -- 1/0, filled after test
            unique_count  INTEGER,
            finished_at   TEXT
        );

        CREATE TABLE IF NOT EXISTS api_calls (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id        TEXT NOT NULL REFERENCES test_runs(run_id),
            call_index    INTEGER NOT NULL,  -- 0-based repeat index
            prompt        TEXT NOT NULL,
            system_prompt TEXT,
            max_tokens    INTEGER NOT NULL,
            temperature   REAL NOT NULL,
            response_text TEXT NOT NULL,
            response_hash TEXT NOT NULL,     -- sha256
            latency_ms    REAL NOT NULL,
            created_at    TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn


@pytest.fixture(scope="session")
def db(request):
    """Session-scoped SQLite connection."""
    path = request.config.getoption("--db")
    conn = _init_db(path)
    yield conn
    conn.close()


class RunLogger:
    """Logs a single test run + its API calls to SQLite."""

    def __init__(self, conn, model, temperature, repeats, test_name):
        self.conn = conn
        self.run_id = uuid.uuid4().hex[:16]
        self.model = model
        self.temperature = temperature
        self.repeats = repeats
        self.test_name = test_name
        self.started_at = datetime.now(timezone.utc).isoformat()

    def log_call(self, index, prompt, response_text, latency_ms,
                 *, system=None, max_tokens=256):
        self.conn.execute(
            """INSERT INTO api_calls
               (run_id, call_index, prompt, system_prompt, max_tokens,
                temperature, response_text, response_hash, latency_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self.run_id, index, prompt, system, max_tokens,
             self.temperature, response_text, fingerprint(response_text),
             latency_ms, datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()

    def finish(self, passed, unique_count):
        self.conn.execute(
            """INSERT INTO test_runs
               (run_id, started_at, model, temperature, repeats, test_name,
                passed, unique_count, finished_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (self.run_id, self.started_at, self.model, self.temperature,
             self.repeats, self.test_name, int(passed), unique_count,
             datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TEMPERATURE = 0


def call_claude(client, model, prompt, *, system=None, max_tokens=256):
    """Single Claude API call with temperature=TEMPERATURE. Returns (text, latency_ms)."""
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        temperature=TEMPERATURE,
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    t0 = time.perf_counter()
    response = client.messages.create(**kwargs)
    latency_ms = (time.perf_counter() - t0) * 1000
    return response.content[0].text, latency_ms


def fingerprint(text):
    """SHA-256 hex digest of a string."""
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

DETERMINISTIC_PROMPT = "What is 7 * 8? Reply with just the number."

FACTUAL_PROMPT = (
    "List the first 10 prime numbers, separated by commas. "
    "Reply with only the numbers, no other text."
)

CODE_PROMPT = (
    "Write a Python function called `fibonacci` that returns the nth Fibonacci number. "
    "Use an iterative approach. Reply with only the code, no explanation."
)


class TestTemperatureZero:
    """All calls use temperature=0; repeated calls should yield identical output."""

    def _run_prompt(self, client, model, repeats, db, test_name, prompt,
                    *, max_tokens=256):
        """Run a prompt N times, log to DB, return (responses, logger)."""
        logger = RunLogger(db, model, TEMPERATURE, repeats, test_name)
        responses = []
        for i in range(repeats):
            text, latency_ms = call_claude(client, model, prompt,
                                           max_tokens=max_tokens)
            logger.log_call(i, prompt, text, latency_ms,
                            max_tokens=max_tokens)
            responses.append(text)
        return responses, logger

    def test_simple_math(self, client, model, repeats, db):
        """Arithmetic should be perfectly deterministic at temp=0."""
        responses, logger = self._run_prompt(
            client, model, repeats, db, "simple_math", DETERMINISTIC_PROMPT)
        unique = set(responses)

        print(f"\n--- simple_math ({repeats} calls, {len(unique)} unique) ---")
        for r in responses:
            print(f"  [{fingerprint(r)[:12]}] {r!r}")

        logger.finish(passed=len(unique) == 1, unique_count=len(unique))

        assert len(unique) == 1, (
            f"Expected identical responses at temperature=0, "
            f"got {len(unique)} unique out of {repeats}:\n"
            + "\n".join(f"  {r!r}" for r in unique)
        )

    def test_factual_list(self, client, model, repeats, db):
        """A constrained factual answer should be deterministic at temp=0."""
        responses, logger = self._run_prompt(
            client, model, repeats, db, "factual_list", FACTUAL_PROMPT)
        unique = set(responses)

        print(f"\n--- factual_list ({repeats} calls, {len(unique)} unique) ---")
        for r in responses:
            print(f"  [{fingerprint(r)[:12]}] {r!r}")

        logger.finish(passed=len(unique) == 1, unique_count=len(unique))

        assert len(unique) == 1, (
            f"Expected identical responses at temperature=0, "
            f"got {len(unique)} unique out of {repeats}:\n"
            + "\n".join(f"  {r!r}" for r in unique)
        )

    def test_code_generation(self, client, model, repeats, db):
        """Code output should be deterministic at temp=0."""
        responses, logger = self._run_prompt(
            client, model, repeats, db, "code_generation", CODE_PROMPT,
            max_tokens=512)
        unique = set(responses)

        print(f"\n--- code_generation ({repeats} calls, {len(unique)} unique) ---")
        for i, r in enumerate(responses):
            print(f"  [{fingerprint(r)[:12]}] response {i} ({len(r)} chars)")

        logger.finish(passed=len(unique) == 1, unique_count=len(unique))

        assert len(unique) == 1, (
            f"Expected identical responses at temperature=0, "
            f"got {len(unique)} unique out of {repeats}:\n"
            + "\n".join(f"  ---\n  {r}\n" for r in unique)
        )

    def test_determinism_summary(self, client, model, repeats, db):
        """
        Run multiple diverse prompts and report an overall determinism rate.
        Fails if any prompt produces non-identical outputs.
        """
        prompts = [
            "What is the capital of France? Reply with just the city name.",
            "Translate 'hello' to Spanish. Reply with one word.",
            "Is 17 a prime number? Reply 'yes' or 'no'.",
            "What color do you get mixing red and blue? One word.",
            "Sort these numbers ascending: 5, 2, 8, 1, 9. Reply with only the sorted numbers.",
        ]

        logger = RunLogger(db, model, TEMPERATURE, repeats, "determinism_summary")
        failures = []
        for prompt in prompts:
            responses = []
            for i in range(repeats):
                text, latency_ms = call_claude(client, model, prompt)
                logger.log_call(i, prompt, text, latency_ms)
                responses.append(text)

            unique = set(responses)
            counts = Counter(responses)

            print(f"\n  Prompt: {prompt!r}")
            for resp, count in counts.most_common():
                print(f"    [{count}/{repeats}] {resp!r}")

            if len(unique) > 1:
                failures.append((prompt, unique))

        logger.finish(passed=len(failures) == 0, unique_count=len(failures))

        assert not failures, (
            f"{len(failures)}/{len(prompts)} prompts produced non-deterministic "
            f"output at temperature=0:\n"
            + "\n".join(
                f"  Prompt: {p!r}\n  Responses: {u}"
                for p, u in failures
            )
        )


# ---------------------------------------------------------------------------
# CLI: python test_temperature_zero.py [--db FILE] [--print-runs | --print-calls]
# ---------------------------------------------------------------------------

def _print_runs(db_path):
    """Print a summary table of all test runs."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM test_runs ORDER BY started_at"
    ).fetchall()
    if not rows:
        print("No test runs recorded yet.")
        return

    # header
    print(f"{'RUN ID':<18} {'STARTED':<22} {'MODEL':<32} {'TEMP':>5}  {'TEST':<22} "
          f"{'REPS':>4}  {'UNIQ':>4}  {'RESULT':<6}")
    print("-" * 130)
    for r in rows:
        status = "PASS" if r["passed"] else "FAIL"
        started = r["started_at"][:19].replace("T", " ")
        temp = r["temperature"]
        print(f"{r['run_id']:<18} {started:<22} {r['model']:<32} "
              f"{temp:>5.1f}  {r['test_name']:<22} {r['repeats']:>4}  "
              f"{r['unique_count']:>4}  {status:<6}")

    print(f"\nTotal runs: {len(rows)}  |  "
          f"Passed: {sum(1 for r in rows if r['passed'])}  |  "
          f"Failed: {sum(1 for r in rows if not r['passed'])}")
    conn.close()


def _print_calls(db_path, *, run_id=None, limit=50):
    """Print individual API calls, optionally filtered by run_id."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    if run_id:
        rows = conn.execute(
            "SELECT * FROM api_calls WHERE run_id = ? ORDER BY call_index",
            (run_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM api_calls ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()

    if not rows:
        print("No API calls recorded" + (f" for run {run_id}." if run_id else "."))
        return

    print(f"{'RUN ID':<18} {'#':>3}  {'TEMP':>5}  {'HASH':<14} {'LATENCY':>9}  "
          f"{'PROMPT':<40} {'RESPONSE'}")
    print("-" * 140)
    for r in rows:
        prompt_short = r["prompt"][:38] + ".." if len(r["prompt"]) > 40 else r["prompt"]
        resp_short = r["response_text"][:60].replace("\n", "\\n")
        print(f"{r['run_id']:<18} {r['call_index']:>3}  "
              f"{r['temperature']:>5.1f}  {r['response_hash'][:12]:<14} "
              f"{r['latency_ms']:>8.0f}ms  "
              f"{prompt_short:<40} {resp_short}")

    conn.close()


if __name__ == "__main__":
    p = _argparse.ArgumentParser(
        description="View temperature=0 test results from the SQLite log.",
        epilog="To run tests: pytest test_temperature_zero.py -v -s",
    )
    p.add_argument("--db", default="temperature_zero_results.db",
                    help="SQLite database path (default: temperature_zero_results.db)")

    sub = p.add_subparsers(dest="command")

    sub.add_parser("runs", help="Print summary of all test runs")

    calls_p = sub.add_parser("calls", help="Print individual API calls")
    calls_p.add_argument("--run-id", help="Filter to a specific run ID")
    calls_p.add_argument("--limit", type=int, default=50,
                         help="Max rows to show (default: 50)")

    args = p.parse_args()

    if not os.path.exists(args.db):
        print(f"Database not found: {args.db}", file=sys.stderr)
        print("Run the tests first:  pytest test_temperature_zero.py -v -s",
              file=sys.stderr)
        sys.exit(1)

    if args.command == "calls":
        _print_calls(args.db, run_id=args.run_id, limit=args.limit)
    else:
        # default to "runs"
        _print_runs(args.db)
