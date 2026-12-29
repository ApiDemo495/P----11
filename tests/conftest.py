import asyncio

import pytest

pytest_plugins = ("pytest_asyncio",)


def run_sync(coro):
    """Run a coroutine on a usable event loop.

    TestClient/anyio close the loop they used and clear it as *current*;
    older helpers then crash with "There is no current event loop" when
    they run after an HTTP test. Never assume get_event_loop() succeeds.
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError("closed")
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


# ---------------------------------------------------------------------------
# Persisted runtime state must not leak between test sessions
# ---------------------------------------------------------------------------
# The engine loads its learned state from ``data/`` at start-up
# (app/config.py: LEARN_STATE_FILE, PHYSICS_STATE_FILE, locks, genesis ...)
# and test runs WRITE it back. The directory is git-ignored, so a dirty copy
# survives from one run to the next and silently changes what the engine
# computes: three exact-value TP-ladder tests and one SL safe-branch test
# passed on a clean checkout and failed on the second run, with no code
# change at all. A test suite whose result depends on the previous test run
# is not a test suite.
#
# Snapshot the directory for the session and restore it at the end, so every
# run starts from the same state and leaves the working tree as it found it.
import os
import shutil
import tempfile


@pytest.fixture(scope="session", autouse=True)
def _isolate_lock_file(tmp_path_factory):
    """Keep manufactured locks out of data/locks.json.

    Engines load persisted locks at start-up. Within one session a lock
    written by an earlier test (old price, old levels) was inherited by the
    next engine, whose fresh cycle then saw TP1 already satisfied — two
    lock-protocol tests failed in the full run and passed in isolation.
    """
    path = tmp_path_factory.mktemp("locks") / "locks.json"
    old = os.environ.get("PRED_LOCKS_PATH")
    os.environ["PRED_LOCKS_PATH"] = str(path)
    yield path
    if old is None:
        os.environ.pop("PRED_LOCKS_PATH", None)
    else:
        os.environ["PRED_LOCKS_PATH"] = old


@pytest.fixture(autouse=True)
def _sim_opt_in(monkeypatch):
    """Block 1: SIM is opt-in via P11_ALLOW_SIM=1 — the test fixture sets
    it (the task contract). Tests that exercise the no-silent-sim ladder
    delete it explicitly (monkeypatch.delenv) to see OFFLINE behaviour."""
    monkeypatch.setenv("P11_ALLOW_SIM", "1")


@pytest.fixture(autouse=True)
def _fresh_locks(_isolate_lock_file):
    """Every test starts with no inherited contract."""
    try:
        os.remove(_isolate_lock_file)
    except OSError:
        pass
    yield


@pytest.fixture(autouse=True)
def _no_ambient_local_servers(monkeypatch):
    """Never let a developer's running Ollama / LM Studio change a test.

    `LocalModel` now probes OpenAI-compatible servers (Ollama, LM Studio,
    llama-server, Jan, ...) as its FIRST rung, because that route needs no
    download. Correct for users, fatal for a suite: with LM Studio running on
    :1234, every "no runtime" test found a live backend and failed with
    `'openai' != 'llama_cpp'` — the tests were describing the machine, not
    the code. Autodetect is off by default here; the tests that exercise
    discovery set these up themselves.
    """
    from app import agents as _ag
    monkeypatch.setenv(_ag.LOCAL_AUTODETECT_ENV, "0")
    monkeypatch.delenv(_ag.LOCAL_ENDPOINT_ENV, raising=False)
    # an explicit endpoint guarantees the probe cannot fall through to the
    # default port sweep even if a test re-enables autodetect
    monkeypatch.setenv(_ag.LOCAL_ENDPOINT_ENV, "http://127.0.0.1:9")
    _ag.invalidate_endpoint_cache()
    yield
    _ag.invalidate_endpoint_cache()


@pytest.fixture(autouse=True)
def _isolate_pred_journal(monkeypatch, tmp_path):
    """A prediction seal written by one test must not make the next test's
    analyse take the duplicate-window path.

    PredictionJournal reads its default path from a module global captured
    at import, so pointing the env var at a tmp file is not enough — patch
    the global itself. Without this, an ETH|tf2 lock sealed by an earlier
    test made test_cognition's analyse skip its ledger write (session run
    failed where the file-only run passed).
    """
    from app import predlock
    monkeypatch.setattr(predlock, "JOURNAL_FILE",
                        str(tmp_path / "prediction_locks.json"))


@pytest.fixture(scope="session", autouse=True)
def _isolate_persisted_state():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    live = os.path.join(root, "data")
    keep = {"market_store", "connectome"}
    backup = None
    if os.path.isdir(live):
        backup = tempfile.mkdtemp(prefix="data_snapshot_")
        dst_b = os.path.join(backup, "data")
        os.makedirs(dst_b, exist_ok=True)
        for name in os.listdir(live):
            if name in keep:
                continue
            src = os.path.join(live, name)
            dst = os.path.join(dst_b, name)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            if os.path.isdir(src):
                shutil.rmtree(src, ignore_errors=True)
            else:
                os.unlink(src)
    yield
    if os.path.isdir(live):
        for name in list(os.listdir(live)):
            if name in keep:
                continue
            p = os.path.join(live, name)
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                try:
                    os.unlink(p)
                except OSError:
                    pass
    if backup is not None:
        dst_b = os.path.join(backup, "data")
        os.makedirs(live, exist_ok=True)
        if os.path.isdir(dst_b):
            for name in os.listdir(dst_b):
                src = os.path.join(dst_b, name)
                dst = os.path.join(live, name)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)
        shutil.rmtree(backup, ignore_errors=True)
