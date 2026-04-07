"""
Test: Claude API temperature=0 determinism.

Sends the same prompt N times with temperature=0 and checks whether
all responses are identical (or near-identical).

Usage:
    pytest test_temperature_zero.py -v
    pytest test_temperature_zero.py -v -k test_temperature_zero --repeats=5
    pytest test_temperature_zero.py -v --model=claude-sonnet-4-20250514

Environment:
    ANTHROPIC_API_KEY  – required
"""

import hashlib
import os
from collections import Counter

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
# Helpers
# ---------------------------------------------------------------------------

def call_claude(client, model, prompt, *, system=None, max_tokens=256):
    """Single Claude API call with temperature=0."""
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return response.content[0].text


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

    def test_simple_math(self, client, model, repeats):
        """Arithmetic should be perfectly deterministic at temp=0."""
        responses = [
            call_claude(client, model, DETERMINISTIC_PROMPT)
            for _ in range(repeats)
        ]
        unique = set(responses)

        print(f"\n--- simple_math ({repeats} calls, {len(unique)} unique) ---")
        for r in responses:
            print(f"  [{fingerprint(r)[:12]}] {r!r}")

        assert len(unique) == 1, (
            f"Expected identical responses at temperature=0, "
            f"got {len(unique)} unique out of {repeats}:\n"
            + "\n".join(f"  {r!r}" for r in unique)
        )

    def test_factual_list(self, client, model, repeats):
        """A constrained factual answer should be deterministic at temp=0."""
        responses = [
            call_claude(client, model, FACTUAL_PROMPT)
            for _ in range(repeats)
        ]
        unique = set(responses)

        print(f"\n--- factual_list ({repeats} calls, {len(unique)} unique) ---")
        for r in responses:
            print(f"  [{fingerprint(r)[:12]}] {r!r}")

        assert len(unique) == 1, (
            f"Expected identical responses at temperature=0, "
            f"got {len(unique)} unique out of {repeats}:\n"
            + "\n".join(f"  {r!r}" for r in unique)
        )

    def test_code_generation(self, client, model, repeats):
        """Code output should be deterministic at temp=0."""
        responses = [
            call_claude(client, model, CODE_PROMPT, max_tokens=512)
            for _ in range(repeats)
        ]
        unique = set(responses)

        print(f"\n--- code_generation ({repeats} calls, {len(unique)} unique) ---")
        for i, r in enumerate(responses):
            print(f"  [{fingerprint(r)[:12]}] response {i} ({len(r)} chars)")

        assert len(unique) == 1, (
            f"Expected identical responses at temperature=0, "
            f"got {len(unique)} unique out of {repeats}:\n"
            + "\n".join(f"  ---\n  {r}\n" for r in unique)
        )

    def test_determinism_summary(self, client, model, repeats):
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

        failures = []
        for prompt in prompts:
            responses = [
                call_claude(client, model, prompt)
                for _ in range(repeats)
            ]
            unique = set(responses)
            counts = Counter(responses)

            print(f"\n  Prompt: {prompt!r}")
            for resp, count in counts.most_common():
                print(f"    [{count}/{repeats}] {resp!r}")

            if len(unique) > 1:
                failures.append((prompt, unique))

        assert not failures, (
            f"{len(failures)}/{len(prompts)} prompts produced non-deterministic "
            f"output at temperature=0:\n"
            + "\n".join(
                f"  Prompt: {p!r}\n  Responses: {u}"
                for p, u in failures
            )
        )
