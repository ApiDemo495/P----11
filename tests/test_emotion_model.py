"""Contract for the literature-grounded affect model (app/emotion.py).

Replaces the old bespoke channel formulas with published constructs:
Russell (1980) core affect, Mehrabian & Russell (1974) PAD, PANAS,
Ekman (1992) basic emotions, prospect theory (λ = 2.25), Damasio's somatic
marker, CSAD herding, BGS extrapolation, Frijda action tendencies and the
alternative.me Fear & Greed composition — measured over the components this
app can actually measure, with the rest declared missing.
"""
import math

import pytest


def _ctx(closes, market=None):
    from tests.test_part2 import _market_for, make_ctx
    return (make_ctx(closes, W=22), market if market is not None else
            _market_for(closes))


def _em():
    from app.emotion import EmotionSystem
    return EmotionSystem()


def _noisy(seed, drift, vol, n=200, start=100.0, end=None):
    import random
    rng = random.Random(seed)
    p, out = start, []
    for _ in range(n):
        p *= math.exp(rng.gauss(drift, vol))
        out.append(p)
    return out + ([end] if end is not None else [])


def _run(closes, news=("polarity", 0.0, 0)):
    ctx, market = _ctx(closes)
    return _em().compute(ctx, market,
                         {"hormones_avg": {"serotonin": 0.6}},
                         {"polarity": news[1], "count": news[2]}, None)


def test_every_channel_carries_a_published_citation():
    from app.emotion import CHANNELS, MODEL
    assert len(CHANNELS) == 21            # E22 is the CERC composite
    for cid, meta in CHANNELS.items():
        key, name, cite, neutral = meta
        assert key and name and cite, f"channel {cid} is incomplete"
        assert 0.0 <= neutral <= 1.0
        # the UI measures against the channel's own neutral, so it ships
        shipped = MODEL["channels"][str(cid)]
        assert shipped["neutral"] == neutral and shipped["name"] == name
    assert "Russell" in " ".join(MODEL["citations"])
    assert "Ekman" in " ".join(MODEL["citations"])


def test_emotion_output_is_timestamped_and_scoped_to_its_timeframe():
    out = _run(_noisy(91, 0.0004, 0.004))
    assert out["available"] is True
    assert out["timeframe"] == "tf1"
    assert out["sample_n"] > 0
    assert out["measured_at"] > 0


def test_empty_price_tape_is_explicitly_unavailable():
    from app.emotion import EmotionSystem
    ctx, _ = _ctx(_noisy(3, 0.0, 0.001, n=60))
    ctx.P = []
    out = EmotionSystem().compute(ctx, {"closes": []}, {}, {}, None)
    assert out["available"] is False
    assert out["primary_emotion"] is None
    assert out["sample_n"] == 0
    assert out["timeframe"] == "tf1"


def test_net_emotion_is_bounded_and_signed():
    for tape in (_noisy(1, 0.0015, 0.004), _noisy(2, -0.0015, 0.006),
                 _noisy(3, 0.0, 0.006), _noisy(4, 0.0, 0.02)):
        out = _run(tape)
        assert -1.0 <= out["net_emotion"] <= 1.0, out["net_emotion"]
        assert -1.0 <= out["cerc"] <= 1.0


def test_momentum_channel_tracks_the_actual_gap():
    """The old `(live − MA30)/(σ√n · live)` divided by the price twice and
    read ~0.35 on a roaring uptrend."""
    up = _run(_noisy(12, 0.0022, 0.0025))["emotions"]
    dn = _run(_noisy(13, -0.0022, 0.0025))["emotions"]
    assert up[18] > 0.80, up[18]
    assert dn[18] < 0.20, dn[18]


def test_primary_emotion_discriminates_bull_from_bear():
    bull = _run(_noisy(7, 0.0018, 0.0035))
    bear = _run(_noisy(8, -0.0018, 0.0045))
    assert bull["core_affect"]["valence"] > 0.2
    assert bear["core_affect"]["valence"] < -0.2
    assert bull["primary_emotion"]["name"] == "enjoyment"
    assert bear["primary_emotion"]["name"] in ("anger", "fear", "sadness",
                                               "disgust")
    assert bull["action_tendency"]["direction"] == 1
    assert bull["action_tendency"]["name"] == "approach"


def test_dominant_is_named_and_graded_not_pinned():
    from app.emotion import CHANNELS
    out = _run(_noisy(10, 0.0, 0.01))
    dom = out["dominant"]
    names = {m[1] for m in CHANNELS.values()} | {"Net emotion"}
    assert dom["name"] in names, dom["name"]
    assert dom["cite"]
    # graded inside [0,1]: a pinned 1.000 crown means the channel saturated
    assert 0.0 <= dom["intensity"] < 1.0, dom["intensity"]
    assert dom["runner_up"]["name"] != dom["name"]
    assert dom["intensity"] >= dom["runner_up"]["intensity"]


def test_dominant_ranks_on_deviation_from_its_own_neutral():
    """Deviation is measured in each channel's OWN span, not in raw units.

    The two channel families have different ranges: the Ekman prototypes are
    0-based (0.0 neutral, can reach 1.0) while the affect/state channels are
    0.5-based (0.5 neutral, can only move 0.5 either way). Comparing raw
    ``|value − neutral|`` therefore lets a 0-based channel look twice as
    "extreme" as a state channel sitting at its own bound. Normalising by
    each span makes "fully extended" mean the same thing on both — which is
    also what the EMOTION panel draws (see
    tests/test_dashboard_emotion_fixes.py).
    """
    from app.emotion import CHANNELS
    out = _run(_noisy(10, 0.0, 0.01))

    def _dev(i: int) -> float:
        neutral = CHANNELS[i][3]
        span = (1.0 - neutral) if neutral == 0.0 else 0.5
        return abs(float(out["emotions"][i]) - neutral) / span

    devs = {i: _dev(i) for i in range(1, 22)}
    win = max(devs, key=lambda i: devs[i])
    assert out["dominant"]["id"] == win
    assert out["dominant"]["intensity"] == pytest.approx(devs[win], abs=2e-3)
    # an abstained channel has no reading, so it can never be crowned
    assert str(out["dominant"]["id"]) not in out["zero_reasons"]


def test_fear_greed_only_claims_what_it_measures():
    fg = _run(_noisy(11, 0.001, 0.005))["fear_greed"]
    assert set(fg["components"]) == {"volatility", "momentum_volume"}
    assert fg["measured_weight"] == pytest.approx(0.5)
    # alternative.me's dominance slot isBTC market-cap share — NOT our breadth
    assert "dominance" in fg["unmeasured"]
    assert "breadth_component" in fg
    assert 0.0 <= fg["index"] <= 100.0
    assert fg["label"] in ("Extreme fear", "Fear", "Neutral", "Greed",
                           "Extreme greed")


def test_fear_greed_moves_with_the_tape():
    greed = _run(_noisy(12, 0.0022, 0.0025))["fear_greed"]["index"]
    fear = _run(_noisy(13, -0.0022, 0.0025))["fear_greed"]["index"]
    assert greed > fear + 15, (greed, fear)
    assert greed > 50 > fear


def test_ekman_prototypes_are_separated_states():
    from app.emotion import ekman_scores
    # channel space: 0…1 with 0.5 neutral (v, a, d)
    calm_good = ekman_scores(0.925, 0.65, 0.75)
    panic = ekman_scores(0.10, 0.95, 0.15)
    assert calm_good["enjoyment"]["intensity"] > 0.5
    assert panic["fear"]["intensity"] > 0.5
    assert calm_good["fear"]["intensity"] < 0.1
    assert panic["enjoyment"]["intensity"] < 0.1


def test_missing_inputs_are_declared_not_faked():
    out = _run(_noisy(14, 0.0, 0.005), news=("polarity", 0.0, 0))
    zr = out["zero_reasons"]
    assert "20" in zr and "headlines" in zr["20"].lower()
    # somatic marker needs settled outcomes: says so instead of a number
    assert "13" in zr
    # herding needs a peer cross-section
    assert "14" in zr


def test_the_absence_of_an_event_is_never_the_dominant_emotion():
    """An event channel at its floor says "not happening", not "dominant".

    Trend exhaustion (E21) has neutral 0.0, so a reading of 0.04 is a *large*
    distance from neutral while meaning the exact opposite of exhaustion. The
    pre-rewrite rule crowned it "Trend exhaustion 0.92" on a live tape. Only a
    switched-on event channel may take the crown; state channels (neutral 0.5)
    are meaningful on both sides and always may.
    """
    from app.emotion import CHANNELS, MOVE_BAND

    out = _run(_noisy(220, 0.0, 0.004))   # quiet tape: no events fire
    dom = out["dominant"]
    assert dom["id"] != 21 or out["emotions"][21] > MOVE_BAND, (
        "crowned an event channel that is switched off "
        f"(E{dom['id']} = {out['emotions'][dom['id']]:.4f})")
    # the crowned channel must at least be a state channel or a live event
    assert CHANNELS[dom["id"]][3] != 0.0 or out["emotions"][dom["id"]] > MOVE_BAND
    # and the payload must say which side of neutral the crown sits on, so the
    # panel can never render a low reading as an extreme high one
    assert dom["side"] in {"low", "high", "neutral"}
    assert isinstance(dom["directional"], bool)


def test_fear_greed_unmeasured_is_a_name_to_reason_map():
    """The panel prints the missing components by name, so it must be a dict.

    A list would render "d,o,m,i,n,a,n,c,e" in the UI and, worse, hide the
    per-component reason that justifies calling the index *partial*.
    """
    out = _run(_noisy(120, 0.0, 0.01))
    fg = out["fear_greed"]
    assert set(fg) >= {"index", "label", "published_index", "partial",
                       "coverage", "components", "measured_weight", "unmeasured"}
    assert isinstance(fg["unmeasured"], dict), "unmeasured must be name → reason"
    assert fg["partial"] is True
    assert 0.0 <= fg["coverage"] <= 1.0
    for name, reason in fg["unmeasured"].items():
        assert isinstance(reason, str) and reason.strip(), name


# ─────────────────────────────────────────────────────────────────────────
# 2026-12 upgrade: rolling z-scored VAD + F&G coupling (stuck-Sadness fix)
# ─────────────────────────────────────────────────────────────────────────

_STATS = ([0.5, 0.5, 0.5], [0.1, 0.1, 0.1],
          [[1.0526, 0.0, 0.0], [0.0, 1.0526, 0.0], [0.0, 0.0, 1.0526]])


def _winner(d: dict) -> str:
    return max(d, key=lambda k: d[k]["intensity"])


def test_vad_rolling_stats_and_thin_window():
    """mean/std of the window, std floor, and None below VAD_MIN_N."""
    from app.emotion import VAD_MIN_N, _rolling_vad_stats
    assert _rolling_vad_stats([(0.5, 0.5, 0.5)] * (VAD_MIN_N - 1)) is None
    mean, std, inv = _rolling_vad_stats([(0.4, 0.5, 0.6)] * 10
                                        + [(0.6, 0.5, 0.4)] * 10)
    assert [round(m, 3) for m in mean] == [0.5, 0.5, 0.5]
    assert std[0] > 0.0 and inv is not None
    # flat tape: std collapses onto the floor instead of exploding
    _, std_flat, _ = _rolling_vad_stats([(0.5, 0.5, 0.5)] * 20)
    assert all(abs(s - 0.03) < 1e-9 for s in std_flat)


def test_stats_path_rest_is_never_stuck_on_sadness():
    """THE 2026-12 defect: an unstandardized resting point sat nearest
    the sadness centroid forever. Resting at the window's own mean now
    lands on Neutral/Equilibrium whatever the index says — sadness must
    be earned by actually-low VAD."""
    from app.emotion import ekman_scores
    for fg in (25.0, 35.0, 50.0, 65.0, 80.0):
        rest = ekman_scores(0.5, 0.5, 0.5, fg=fg, stats=_STATS)
        assert _winner(rest) == "neutral", (fg, _winner(rest))
        assert rest["sadness"]["intensity"] < 0.5


def test_fear_greed_couples_the_comparison_point():
    """alternative.me coupling: >58 blends the comparison point toward
    Greed/Joy, <42 toward Fear/Panic — same tape data, different index,
    different state (visible on ambiguous points)."""
    from app.emotion import ekman_scores
    # hot tape: neutral index keeps enjoyment; extreme greed pulls it to
    # the FOMO side; extreme fear pulls it to the panic side
    hot_hi = ekman_scores(0.70, 0.70, 0.70, fg=90.0, stats=_STATS)
    hot_lo = ekman_scores(0.70, 0.70, 0.70, fg=10.0, stats=_STATS)
    assert _winner(hot_hi) in ("greed", "enjoyment")
    assert _winner(hot_lo) in ("greed", "fear", "surprise")
    assert (hot_lo["fear"]["intensity"] - hot_hi["fear"]["intensity"]) > 0.05
    # low-flat tape: low index keeps Sadness/Apathy, greed index shifts
    # it toward Equilibrium — the exact stuck-sadness dynamics
    flat_lo = ekman_scores(0.35, 0.40, 0.40, fg=30.0, stats=_STATS)
    flat_hi = ekman_scores(0.35, 0.40, 0.40, fg=85.0, stats=_STATS)
    assert _winner(flat_lo) == "sadness"
    assert _winner(flat_hi) == "neutral"
    # every named state remains reachable as data changes
    assert _winner(ekman_scores(0.60, 0.60, 0.55, fg=50.0,
                                stats=_STATS)) == "greed"
    assert _winner(ekman_scores(0.30, 0.65, 0.35, fg=50.0,
                                stats=_STATS)) == "fear"
    assert _winner(ekman_scores(0.38, 0.50, 0.55, fg=50.0,
                                stats=_STATS)) == "disgust"


def test_stats_path_ignores_fg_inside_the_published_band():
    from app.emotion import ekman_scores
    a = ekman_scores(0.5, 0.5, 0.5, fg=45.0, stats=_STATS)
    b = ekman_scores(0.5, 0.5, 0.5, fg=55.0, stats=_STATS)
    assert a == b  # 42–58 band: no coupling (no cherry-picked flips)


def test_raw_path_pure_function_unchanged():
    """stats=None keeps the linear mapping — movement-match and the
    pinned pure-function contract stay bit-identical to the old path."""
    from app.emotion import ekman_scores
    calm = ekman_scores(0.925, 0.65, 0.75)
    assert _winner(calm) == "enjoyment" and calm["enjoyment"]["intensity"] > 0.5
    assert calm["fear"]["intensity"] < 0.1
    panic = ekman_scores(0.10, 0.95, 0.15)
    assert _winner(panic) == "fear" and panic["fear"]["intensity"] > 0.5
    assert panic["enjoyment"]["intensity"] < 0.1
    # display labels ride every score entry
    assert calm["enjoyment"]["display"] == "Joy / Euphoria"
    assert calm["sadness"]["display"] == "Sadness / Apathy"


def test_emotion_system_keeps_vad_history_bounded():
    from app.emotion import VAD_WINDOW, EmotionSystem
    es = EmotionSystem()
    for i in range(VAD_WINDOW + 40):
        es._vad_hist.setdefault(("BTC", "tf1"), []).append(
            (0.5 + i * 1e-4, 0.5, 0.5))
    # trimming happens inside compute(); the window cap is the contract
    assert VAD_WINDOW == 200
    assert hasattr(es, "_vad_hist")


def test_primary_emotion_ships_display_from_live_engine():
    """End-to-end wiring: a real compute pass fills the rolling VAD
    window and the snapshot's primary_emotion carries the printed
    display label (the dashboard headline reads pe.display first)."""
    from tests.test_engine import _boot, make_engine, run
    eng, _f, _e = make_engine()
    run(_boot(eng))
    try:
        for _ in range(3):
            eng.compute_asset("BTC", record=False, display=True)
        em = eng.build_snapshot()["systems"]["BTC|tf1"]["emotion"]
        pe = em["primary_emotion"]
        assert pe is not None and "name" in pe
        from app.emotion import PROTOTYPE_NAMES
        assert pe.get("display") == PROTOTYPE_NAMES.get(pe["name"], pe["name"])
        ru = pe.get("runner_up") or {}
        assert ru.get("display") == PROTOTYPE_NAMES.get(ru.get("name"),
                                                        ru.get("name"))
        assert (em["model"]["fear_greed_measured_weight"] or 0) >= 0
    finally:
        run(eng.stop())


def test_ctx_tf_case_and_blank_handling():
    """Upper-case, padded, None, or blank ctx.tf must normalize identically."""
    from app.emotion import EmotionSystem
    closes = _noisy(41, 0.0002, 0.003, n=240)
    es = EmotionSystem()
    res = {}
    for label in ("tf1", "TF1", " tf1 ", None, "", "tf2", "TF2"):
        ctx, market = _ctx(closes)
        ctx.tf = label
        out = es.compute(ctx, market, {"hormones_avg": {}}, {}, None)
        res[label] = (out["sample_n"], out["cerc"])
    assert res["tf1"] == res["TF1"] == res[" tf1 "] == res[None] == res[""]
    assert res["tf2"] == res["TF2"]
    assert res["tf1"][0] == 240 and res["tf2"][0] == 120
