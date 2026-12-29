"""The dashboard must survive the payload it is actually given.

Static greps cannot catch the bug that shipped here: ``loadEmotion`` read
``fg.unmeasured.join(", ")`` while the engine sends a *name → reason* map, and
``loadAgents`` read ``a.local.install`` while the installer is exposed as a
top-level ``a.installer``. Both render ``undefined`` (or throw) in a real
browser, and both would pass any test that only asserts a string appears in
``app.js``.

So these tests EXTRACT the rendering block out of ``static/app.js`` verbatim
and execute it under Node against a real payload. If the JS and the API ever
disagree again, this fails instead of the panel going blank.
"""
from __future__ import annotations

import json
import shutil
import time
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP_JS = ROOT / "static" / "app.js"

# pytest is run both from the repo root and from tests/ in this project, so
# make `import app.*` work regardless of which one we were started in.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(shutil.which("node") is None,
                                reason="node is needed to execute the render block")

PRELUDE = r"""
const fmt = (v, n = 3) => (v === null || v === undefined || Number.isNaN(v))
  ? "\u2014" : Number(v).toFixed(n);
const esc = (v) => String(v ?? "").replace(/&/g, "&amp;")
  .replace(/</g, "&lt;").replace(/>/g, "&gt;");
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const api = async () => ({});
const toast = () => {};
"""


def _node(script: str) -> str:
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True,
                          timeout=120, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def _slice(start_marker: str, end_marker: str) -> str:
    src = APP_JS.read_text()
    i = src.index(start_marker)
    j = src.index(end_marker, i)
    return src[i:j]


def _emotion_payload() -> dict:
    """A real engine payload — never a hand-written stub.

    Driving the real engine is the whole point: a stub would just repeat
    whatever shape this test already believes the API has.
    """
    from test_engine import make_engine, run, _boot
    eng, _f, _e = make_engine()
    run(_boot(eng))
    eng.compute_asset("BTC", record=False, display=True)
    return eng.build_snapshot()["systems"]["BTC|tf1"]["emotion"]


def _render_fear_greed(em: dict) -> str:
    body = _slice('        const fg = em.fear_greed || null;',
                  '        const ca = em.core_affect') + "\nreturn fgHtml;"
    script = (PRELUDE
              + "const em = " + json.dumps(em) + ";\n"
              + "const out = (function () {\n" + body + "\n})();\n"
              + 'console.log(out.replace(/<[^>]+>/g, " ").replace(/\\s+/g, " ").trim());')
    return _node(script)


def test_fear_greed_renders_partial_composite_without_throwing():
    em = _emotion_payload()
    assert em["fear_greed"]["partial"] is True
    assert isinstance(em["fear_greed"]["unmeasured"], dict)

    out = _render_fear_greed(em)
    assert "fear" in out.lower()
    # every unmeasured component must be NAMED, not iterated as characters
    for name in em["fear_greed"]["unmeasured"]:
        assert name in out.lower(), f"{name} missing from the panel text: {out}"
    assert "partial" in out.lower()
    assert "%" in out
    # and it must not leak the raw map/array rendering
    assert "[object Object]" not in out
    assert "undefined" not in out


def test_fear_greed_absent_renders_nothing_rather_than_undefined():
    em = dict(_emotion_payload())
    em["fear_greed"] = None
    assert _render_fear_greed(em) == ""


def test_agents_panel_reads_the_top_level_installer():
    """The installer is ``agents.installer``, not ``agents.local.install``.

    Reading the wrong path left the whole local-agent panel undefined — which
    is why the app looked like it was "not downloading" even while it was.
    """
    payload = {
        "installer": {
            "state": "failed", "phase": "model", "backend": "llama_cpp",
            "installed": False, "model_present": False,
            "model_label": "Qwen2-0.5B-Instruct (Q4_K_M)",
            "model_size": "~400 MB", "bytes_on_disk": 0,
            "ollama": {"ok": False, "detail": "ConnectError", "models": []},
            "compiler": {"ok": True, "cxx": "g++"},
            "steps": [{"step": "llama_cpp", "ok": True, "reason": "0.3.37"},
                      {"step": "model", "ok": False, "reason": "hub unreachable"}],
            "log": ["line one"], "error": "no model file",
            "auto": {"state": "failed", "attempts": 2,
                     "last_error": "hub unreachable"},
        },
        "local": {"available": False, "label": "unavailable", "ram_gb": 3.8},
    }
    body = _slice('    const lo = a.local || {};', '    const autoRunning =')
    body = body.replace('    const lo = a.local || {};',
                        '    const lo = a.local || {};', 1)
    script = (PRELUDE
              + "const a = " + json.dumps(payload) + ";\n"
              + 'let captured = "";\n'
              + 'const $ = (sel) => ({ set innerHTML(v) '
                '{ if (sel === "#ag-local") captured = v; },\n'
              + '                      addEventListener() {}, disabled: false, '
                'textContent: "" });\n'
              + body + "\n"
              + 'console.log(captured.replace(/<[^>]+>/g, " ").replace(/\\s+/g, " ").trim());')
    out = _node(script)
    for needle in ("llama_cpp", "hub unreachable", "ConnectError", "g++",
                   "Qwen2-0.5B-Instruct", "re-probe runtime"):
        assert needle.lower() in out.lower(), f"{needle!r} not rendered: {out[:500]}"
    assert "undefined" not in out
    assert "[object Object]" not in out


def test_retry_route_is_wired_to_a_visible_button():
    js = APP_JS.read_text()
    assert 'api("/api/agents/local/retry"' in js
    assert 'id="ag-retry"' in js


def test_a_ready_brain_with_no_vote_is_not_painted_offline():
    """A ready connectome whose first GRC has not passed yet must stay green.

    Live screenshot: red chip "brain offline — vote withheld" while the BRAIN
    tab showed FlyWire ready with 138,639 neurons. `brain.vote` is null until
    the first GRC produces one, and `systems[].brain` is only rebuilt at GRC,
    so on a freshly booted board every window looked brain-dead.

    The chip block is extracted from app.js and executed with the real engine
    payload shape: ready=true, vote=null.
    """
    src = (ROOT / "static" / "app.js").read_text()
    start = src.index("    const lb = S.snap?.brain || null;")
    end = src.index('    led("#led-brain"', start)
    body = src[start:end]

    def run(snapshot: dict) -> str:
        script = (PRELUDE
                  + "const S = { snap: " + json.dumps(snapshot) + ", _brainOkAt: 0 };\n"
                  + 'let chip = "";\n'
                  + "const led = () => {};\n"
                  + 'const $ = () => null;\n'
                  + body + "\n"
                  + "console.log(JSON.stringify(bc));")
        return _node(script)

    # the component says ready, but the chip it handed us says absent (a
    # stale chip object / a window that has not been re-analysed): the board
    # must believe the STATE, not the stale text
    ready_stale_chip = {
        "ts": time.time(),   # must be REAL: a future ts makes snapAge negative
        "brain": {"state": "ready", "ready": True,
                  "chip": {"kind": "absent",
                           "text": "brain offline — vote withheld"},
                  "vote": None, "pass_age_s": 3.0},
        "systems": {"BTC|tf1": {"brain": {"flywire": None}}},
    }
    out = json.loads(run(ready_stale_chip))
    assert out["kind"] == "ok", out
    assert "offline" not in out["text"].lower(), out

    # a ready component with NO chip at all must also stay green
    ready_no_chip = {
        "ts": time.time(),
        "brain": {"state": "ready", "ready": True, "chip": None,
                  "vote": None, "pass_age_s": 3.0},
        "systems": {},
    }
    out = json.loads(run(ready_no_chip))
    assert out["kind"] == "ok", out
    assert "FlyWire" in out["text"], out

    # ...and a genuinely absent brain must still say so
    absent = {"ts": time.time(),
              "brain": {"state": "absent", "ready": False,
                        "chip": {"kind": "absent",
                                 "text": "brain offline — vote withheld"},
                        "vote": None, "pass_age_s": None},
              "systems": {}}
    out2 = json.loads(run(absent))
    assert out2["kind"] != "ok", out2


def test_feed_reports_why_the_tape_is_simulated():
    """'SIMULATED' is a fact; WHY it is simulated is the honest part.

    The user asked for real data. If the host cannot reach an exchange the app
    still runs, but it must say that the real feed was tried and failed rather
    than presenting the simulator as a design choice.
    """
    import app.feed as F
    assert hasattr(F.MarketFeed, "prices")
    src = (ROOT / "app" / "feed.py").read_text()
    assert '"real_reason"' in src and '"real_attempts"' in src
    assert "_real_error" in src, "the failure must be recorded, not swallowed"


def test_chan_visible_cols_hides_all_zero_columns():
    """Phase 2 (P-11): the DB BRAIN channel heatmap hides all-zero class
    columns EXPLICITLY (Σ|drive| = 0 → gone, count reported), instead of
    relying on the top-9 sort to push zeros below the cut — which
    silently fails once fewer than 9 nonzero classes exist.

    Extracts the pure helper from app.js verbatim and executes it under
    Node against synthetic matrices, exactly like the render blocks
    above.
    """
    # chanVisibleCols delegates its top-9 selection to the shared
    # dbMatrixKeep filter, so the Node script gets both verbatim.
    script = (_slice("function dbMatrixKeep", "/* dbMatrixKeep:END */")
              + "\n"
              + _slice("function chanVisibleCols", "function renderCorel")) + r"""
    // 5 classes, 2 all-zero columns (the CX/AN-shaped failure mode)
    const classes = ["A", "ZERO1", "B", "ZERO2", "C"];
    const matrix = [
      [1, 0, 2, 0, 3],
      [-4, 0, 0.5, 0, 0],
    ];
    const out = chanVisibleCols(classes, matrix);
    if (out.hidden !== 2) throw new Error("hidden=" + out.hidden);
    if (out.nonzero !== 3) throw new Error("nonzero=" + out.nonzero);
    // descending |drive|: A=5, C=3, B=2.5
    const names = out.cols.map(i => classes[i]);
    if (JSON.stringify(names) !== JSON.stringify(["A", "C", "B"]))
      throw new Error("order=" + JSON.stringify(names));
    if (out.cols.some(i => classes[i].indexOf("ZERO") === 0))
      throw new Error("zero column visible");

    // more than 9 nonzero → top-9 kept, the zero column still absent
    const many = Array.from({length: 12}, (_, i) => "K" + i).concat(["Z"]);
    const m2 = [many.map((_, j) => j === 12 ? 0 : (j + 1))];  // 13 cols, Z all-zero
    const out2 = chanVisibleCols(many, m2);
    if (out2.cols.length !== 9) throw new Error("top9=" + out2.cols.length);
    if (out2.hidden !== 1) throw new Error("hidden2=" + out2.hidden);
    if (out2.cols.includes(12)) throw new Error("zero in top9");

    // everything zero → nothing shown, all hidden (honest empty)
    const out3 = chanVisibleCols(["X", "Y"], [[0, 0], [0, 0]]);
    if (out3.cols.length !== 0 || out3.hidden !== 2)
      throw new Error("all-zero case failed: " + JSON.stringify(out3));
    console.log("OK");
    """
    assert _node(script) == "OK"

    # the renderer must actually call the helper (wiring pin — it may
    # pass pre-computed |drive| totals as the optional 3rd argument)
    src = APP_JS.read_text()
    assert "chanVisibleCols(cm.classes, cm.matrix" in src
    assert "all-zero class column" in src, "the hidden count must be shown"
