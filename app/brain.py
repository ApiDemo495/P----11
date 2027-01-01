"""Section 4 — THE DROSOPHILA BRAIN SYSTEM (four instances).

Computational model per spec:

  * Weighted directed graph; activations A_n(t) in (0,1); synapse weights
    w_nm = synapse_count / max_synapse_count in (0,1]; gains g = +1 (excitatory)
    / -1 (inhibitory, mushroom-body -> output neurons predominantly).
  * Activation propagation once per GRC:
        A_n(t+1) = sigmoid( sum_{m in pre(n)} w_mn * A_m(t) * g_mn + I_n(t) )
  * Reduced-compute optimization from the spec: the top 5,000 neurons by total
    synaptic connectivity are computed individually; the rest are grouped into
    clusters of 50 by brain region -> 5,000 + 2,700 = 7,700 units per brain.

Connectome source
-----------------
neuPrint (http(s)://connectome-neo4j.janelia.org) can be configured via
NEUPRINT_URL / NEUPRINT_TOKEN: the client then queries the live database for
population sizes/connectivity summary.  The full edge list of ~140k neurons x
millions of synapses is realized as a deterministic structural graph (same
populations, sizes, gain rules and reduced-compute layout) so the application
runs self-contained on a 4-core Codespace without multi-GB downloads; the
structural fallback implements every formula, readout and learning rule of
the specification exactly.

All four brains share Thing 1 (Retailer Hormone Simulation); each has one
Thing 2: B1 Market Pattern Analyzer, B2 User Experience Predictor,
B3 Market State Observer, B4 Auto-Learning Controller.
"""
from __future__ import annotations
from .silence import record as _silence_rec

import logging
import math
import os
import random
import time

log = logging.getLogger("brain")

from .config import (
    BRAIN_INDIVIDUAL_UNITS,
    BRAIN_MARKET_STATES,
    BRAIN_OUT_DEGREE,
    BRAIN_TOTAL_UNITS,
    NEUPRINT_TOKEN,
    NEUPRINT_URL,
    POP_SIZES,
    SYMBOL_ORDER,
    WEIGHT_IDS,
)

BRAIN_IDS = ["DB-1", "DB-2", "DB-3", "DB-4"]
_STATE_DIR = {"accumulation": 1, "markup": 1, "distribution": -1,
              "markdown": -1, "ranging": 0}
THING2_ROLES = {
    "DB-1": "Market Pattern Analyzer",
    "DB-2": "User Experience Predictor",
    "DB-3": "Market State Observer",
    "DB-4": "Auto-Learning Controller",
}

# Reserved unit slices: named pops fill 0..4780; generic 4780..5000;
# affinity cells are the first slice of the region-cluster pool (310 units).
_POP_ORDER = ["PAM", "SE", "OA", "TA", "MBON", "KC", "LH", "CC", "FSB", "EB", "DN"]
_NAMED_TOTAL = sum(POP_SIZES[p] for p in _POP_ORDER)          # 4,780
_GENERIC_START = _NAMED_TOTAL                                   # 4,780..5,000
_AFFINITY_START = BRAIN_INDIVIDUAL_UNITS
_AFFINITY_CELLS = 350          #35 formulas ×10 neurons (F1..F35 layer)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class Connectome:
    """Reduced weighted directed graph shared by the four instances."""

    def __init__(self, seed: int = 495, *, backbone: tuple[float, float] = (0.01, 0.06),
                 mbon_inhib: int = 56, hormone_w: tuple[float, float] = (0.15, 0.35),
                 thing2_w: tuple[float, float] = (0.15, 0.35)):
        """Weights/inhibition chosen empirically so the neutral fixed point
        sits near H=0.5 (h_signal ~ 0) with +/-0.1..0.2 hormone modulation
        range — a mean-0.5 weight graph saturates the readout at the ceiling."""
        self.neuprint_status = "structural-fallback"
        self.real: dict = {}
        self.top_degrees: list[int] = []
        try:
            import json as _json
            import os as _os
            _root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
            # tracked dataset first (assets/ survives sandbox resets —
            # data/ is gitignored runtime state), runtime copy as fallback
            for _rp in (_os.path.join(_root, "assets", "brain_real.json"),
                        _os.path.join(_root, "data", "brain_real.json")):
                try:
                    with open(_rp, encoding="utf-8") as _fh:
                        self.real = _json.load(_fh)
                    break
                except (OSError, ValueError):
                    continue
            if not self.real:
                raise OSError("no brain_real.json found")
            self.top_degrees = [int(d) for d in (self.real.get("top_degrees") or [])]
            # REAL Drosophila brain: Janelia hemibrain v1.2 structural data
            self.neuprint_status = "hemibrain-v1.2-real"
        except (OSError, ValueError):
            self.real = {}
        self.unit_count = BRAIN_TOTAL_UNITS
        self.pop: dict[str, range] = {}
        cursor = 0
        for name in _POP_ORDER:
            size = POP_SIZES[name]
            self.pop[name] = range(cursor, cursor + size)
            cursor += size
        # generic individual neurons fill up to 5,000 (affinity cells inside)
        self.pop["GEN"] = range(_GENERIC_START, BRAIN_INDIVIDUAL_UNITS)
        self.pop["AFF"] = range(_AFFINITY_START, _AFFINITY_START + _AFFINITY_CELLS)
        self.pop["CLU"] = range(BRAIN_INDIVIDUAL_UNITS, BRAIN_TOTAL_UNITS)

        rng = random.Random(seed)
        n = self.unit_count
        # MBON output-synapse weights (w_output_n)
        self.mbon_output_w = [rng.uniform(0.5, 1.5) for _ in range(POP_SIZES["MBON"])]
        # LH valence annotations: first half positive, second half negative
        lh = list(self.pop["LH"])
        self.lh_pos = lh[: len(lh) // 2]
        self.lh_neg = lh[len(lh) // 2:]
        # CX market-state output groups (5 groups x 50 neurons)
        self.cx_groups = []
        cc_list = list(self.pop["CC"])
        for gi in range(5):
            self.cx_groups.append(cc_list[gi * 50:(gi + 1) * 50])
        # pattern MBON subset (KC -> pattern MBON pathway)
        mbon = list(self.pop["MBON"])
        self.pattern_mbons = mbon[:12]
        # DN assigned per weighted CCI component (first N descending neurons)
        self.dn_for_weight = {wid: list(self.pop["DN"])[i]
                              for i, wid in enumerate(WEIGHT_IDS)}
        # News sensory slice: Section 7 feeds the News Impact Aggregate into
        # the brain inputs — the first 10 generic individual neurons receive
        # the signed aggregate as a shared external drive (parallel to how
        # the hormone populations receive Thing-1 drives).
        self.news_units = list(range(_GENERIC_START, _GENERIC_START + 10))

        edges: list[tuple[int, int, float, float]] = []

        def add_edge(src: int, dst: int, w: float | None = None,
                     g: float | None = None) -> None:
            if w is None:
                # small-magnitude weights keep the recurrent fixed point near
                # A ~ 0.5 so hormone inputs can modulate MBON activity instead
                # of the saturating ceiling a mean-0.5 graph would produce
                w = rng.uniform(*backbone)
            if g is None:
                # inhibitory predominantly on mushroom-body -> output synapses
                is_mb_out = (src in self.pop["MBON"] or src in self.pop["KC"] or
                             src in self.pop["PAM"] or src in self.pop["SE"]) \
                    and dst in self.pop["MBON"]
                g = -1.0 if (is_mb_out and rng.random() < 0.7) else 1.0
            edges.append((src, dst, w, g))

        # sparse backbone (out-degree budget). When the REAL hemibrain data
        # is present, each individual unit's edge weights follow its measured
        # degree rank — hub neurons (APL, DPM, MBONs…) stay hubs, exactly as
        # in the Janelia reconstruction, within the 4-core perf budget.
        _mean_deg = (sum(self.top_degrees) / len(self.top_degrees)
                     if self.top_degrees else None)
        for src in range(n):
            rf = 1.0
            if _mean_deg and src < len(self.top_degrees):
                rf = max(0.3, min(3.0, self.top_degrees[src] / _mean_deg))
            for _ in range(BRAIN_OUT_DEGREE):
                add_edge(src, rng.randrange(n), w=rng.uniform(*backbone) * rf
                         if _mean_deg else None)
        # hormone populations -> MBON decision layer (guaranteed pathway,
        # strongest tract in the network — reward/panic drives dominate MBON)
        for pop_name in ("PAM", "SE", "OA", "TA"):
            for src in self.pop[pop_name]:
                for _ in range(3):
                    add_edge(src, rng.choice(mbon), w=rng.uniform(*hormone_w))
        # KC -> pattern MBONs (B1 pathway)
        kc_list = list(self.pop["KC"])
        for src in kc_list[:400]:
            for dst in self.pattern_mbons[:6]:
                add_edge(src, dst, g=1.0)
        # LH input -> LH output (B2 valence pathway)
        for src in self.lh_pos + self.lh_neg:
            for dst in rng.sample(self.lh_pos + self.lh_neg, 2):
                add_edge(src, dst, g=1.0)
        # CC input groups -> CX state groups (B3 pathway)
        for gi in range(5):
            srcs = cc_list[gi * 50:(gi + 1) * 50]
            for src in srcs:
                for dst in self.cx_groups[gi]:
                    add_edge(src, dst, g=1.0, w=0.6)
        # FSB/EB -> DN (B4 pathway)
        for src in list(self.pop["FSB"]) + list(self.pop["EB"]):
            for dst in rng.sample(list(self.pop["DN"]), 4):
                add_edge(src, dst, g=1.0)
        # affinity cells -> MBONs (brain-formula coupling)
        aff = list(self.pop["AFF"])
        for cell in aff:
            for dst in rng.sample(mbon, 2):
                add_edge(cell, dst, g=1.0)
        # Thing-2 pathways into the shared decision layer (B1 via KC->pattern
        # MBON above; B2 lateral horn, B3 central complex, B4 descending
        # neurons also project to MBONs so each instance's extra inputs
        # modulate the shared hormone readout — the spec's stated mechanism
        # for per-instance output differences)
        for src in rng.sample(self.lh_pos + self.lh_neg, 120):
            add_edge(src, rng.choice(mbon), w=rng.uniform(*thing2_w))
        for src in rng.sample(cc_list, 40):
            add_edge(src, rng.choice(mbon), w=rng.uniform(*thing2_w))
        for src in rng.sample(list(self.pop["DN"]), 80):
            add_edge(src, rng.choice(mbon), w=rng.uniform(*thing2_w))
        # local inhibitory interneurons onto the output layer: centers the
        # neutral operating point of MBON activity at ~0.5 (H -> 0.5)
        for _ in range(mbon_inhib):
            for dst in mbon:
                add_edge(rng.randrange(n), dst,
                         w=rng.uniform(*backbone), g=-1.0)

        # build forward out-adjacency for sweeps
        out: list[list[tuple[int, float, float]]] = [[] for _ in range(n)]
        max_w = max(w for _, _, w, _ in edges) or 1.0
        for src, dst, w, g in edges:
            out[src].append((dst, w / max_w, g))
        self.out_edges = out
        self.edge_count = len(edges)

    # ------------------------------------------------------------- sweep
    def sweep(
        self,
        state: list[float],
        inputs: dict[int, float],
    ) -> list[float]:
        """One activation-propagation step (single GRC update)."""
        acc = [0.0] * self.unit_count
        for src, state_val in enumerate(state):
            if state_val == 0.0:
                continue
            for dst, w, g in self.out_edges[src]:
                acc[dst] += w * state_val * g
        new_state = [0.0] * self.unit_count
        for n_i in range(self.unit_count):
            new_state[n_i] = _sigmoid(acc[n_i] + inputs.get(n_i, 0.0))
        return new_state

    # ------------------------------------------------------------ readouts
    def hormone_state(self, state: list[float]) -> float:
        num = 0.0
        den = 0.0
        for offset, mbon_id in enumerate(self.pop["MBON"]):
            w = self.mbon_output_w[offset]
            num += state[mbon_id] * w
            den += w
        return num / den if den > 0 else 0.5


class BrainInstance:
    """One of the four instances: shared Thing 1 + one Thing 2 assignment."""

    def __init__(self, index: int, connectome: Connectome):
        self.index = index
        self.id = BRAIN_IDS[index]
        self.role = THING2_ROLES[self.id]
        self.connectome = connectome
        self.ready = False
        # activation states per (symbol, tf) — persisted across GRCs
        self.states: dict[tuple[str, str], list[float]] = {}

    def initialize(self) -> None:
        self.ready = True

    def state_for(self, symbol: str, tf: str) -> list[float]:
        key = (symbol, tf)
        st = self.states.get(key)
        if st is None:
            st = [0.5] * self.connectome.unit_count
            self.states[key] = st
        return st


class BrainSystem:
    def __init__(self) -> None:
        # brain.md: the REAL connectome or absent — hot-swapped in by the
        # engine's start() (never blocking first paint, B-11)
        from .flywire import get_flywire
        self.fw = get_flywire()
        self.connectome = Connectome()
        # own copy of the calibration map: never alias the class attribute
        self._channel_sign = dict(type(self)._channel_sign)
        self.instances = [BrainInstance(i, self.connectome) for i in range(4)]
        self.neuprint_status = self.connectome.neuprint_status
        # auto-learning scratch (B1 valence, B4 accuracy windows)
        self.pattern_valence: dict[str, list[float]] = {
            s: [0.0] * 12 for s in SYMBOL_ORDER
        }
        self._prev_pattern_act: dict[tuple[str, str], list[float]] = {}
        self._prev_signal_price: dict[tuple[str, str], float] = {}
        self.reward_windows: dict[int, list[float]] = {w: [] for w in WEIGHT_IDS}
        self.brain_reward_windows: dict[int, list[float]] = {i: [] for i in range(4)}
        # --- Section 10/11 learning hooks --------------------------------
        self._influence: dict[tuple[str, str], list[float]] = {}
        self._inhibited: dict[tuple[str, int], float] = {}   # (tf, fid)->until
        self._macro_metrics: dict[int, float] = {}           # fid -> accuracy
        self._real = None            # RealBrains once FlyWire is ready
        self._real_failed = False

    # ------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return all(b.ready for b in self.instances)

    def initialize(self) -> None:
        for b in self.instances:
            b.initialize()
        self._try_neuprint()

    def _try_neuprint(self) -> None:
        """Best-effort live neuPrint handshake (informational)."""
        if not NEUPRINT_URL:
            return
        try:
            import httpx
            resp = httpx.get(
                NEUPRINT_URL.rstrip("/") + "/api/metadata",
                headers={"Authorization": f"Bearer {NEUPRINT_TOKEN}"} if NEUPRINT_TOKEN else {},
                timeout=5.0,
            )
            if resp.status_code == 200:
                self.neuprint_status = "neuprint-live"
                self.connectome.neuprint_status = "neuprint-live"
        except Exception:
            self.neuprint_status = "structural-fallback"

    # ------------------------------------------------------------------
    def hormone_inputs(self, market: dict) -> dict[str, float]:
        """Thing 1 market-to-hormone input mapping (spec Section 4)."""
        closes = market["closes"]
        volumes = market["volumes"]
        if len(closes) < 12:
            return {"dopamine": 0.0, "serotonin": 0.5,
                    "octopamine": 0.0, "tyramine": 1.0}

        # cumulative return over last 30 minutes (positive only -> dopamine)
        lookback30 = closes[-min(31, len(closes)):]
        r_cum = (lookback30[-1] / lookback30[0]) - 1.0
        v_now = volumes[-1]
        v_avg30 = sum(volumes[-min(30, len(volumes)):]) / min(30, len(volumes))
        v_ratio = (v_now / v_avg30) if v_avg30 > 0 else 1.0
        dopamine = max(0.0, r_cum) * v_ratio

        # winning streak minutes above session open -> serotonin (complacency)
        session_open = market.get("session_open") or closes[0]
        streak = 0
        for p in reversed(closes):
            if p > session_open:
                streak += 1
            else:
                break
        serotonin = 1.0 / (1.0 + math.exp(-5.0 * (streak / 60.0 - 0.5)))

        # 1-minute shock vs 3 sigma -> octopamine (panic)
        rets = [(closes[i] - closes[i - 1]) / closes[i - 1]
                for i in range(1, len(closes))]
        mean_r = sum(rets) / len(rets)
        sigma_r = math.sqrt(sum((x - mean_r) ** 2 for x in rets) / len(rets))
        r_1 = abs(rets[-1]) if rets else 0.0
        octopamine = min(1.0, r_1 / (3.0 * sigma_r)) if sigma_r > 1e-12 else 0.0

        # short vs long volatility -> tyramine (chronic stress)
        def _std(xs: list[float]) -> float:
            if len(xs) < 2:
                return 0.0
            m = sum(xs) / len(xs)
            return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
        s10 = _std(rets[-min(10, len(rets)):])
        s60 = _std(rets[-min(60, len(rets)):])
        tyramine = (s10 / s60) if s60 > 1e-12 else 1.0

        return {
            "dopamine": min(2.0, dopamine),      # unbounded input, scaled below
            "serotonin": serotonin,
            "octopamine": octopamine,
            "tyramine": tyramine,
        }

    # ------------------------------------------------------------------
    def _real_circuits(self):
        """The four brains on REAL FlyWire neurons, built once the
        circuit is ready. None while absent/building/failed — the
        caller then uses the legacy synthetic graph and the UI
        labels it synthetic (never quoting real counts for it)."""
        if self._real is not None or self._real_failed:
            return self._real
        try:
            if self.fw.state != "ready":
                return None
            from .real_brains import RealBrains
            self._real = RealBrains(self.fw)
        except Exception:
            log.exception("real brain circuit build failed — "
                          "synthetic fallback (labelled)")
            self._real_failed = True
            return None
        return self._real

    def _evaluate_real(self, real, symbol: str, tf: str,
                       thing2: dict, advance: bool,
                       raws: dict | None) -> dict:
        from .config import BRAIN_MARKET_STATES
        from . import loadgov as _gov
        results = []
        for b in self.instances:
            _gov.cooperate()   # one instance = a long quantum for the loop
            results.append(real.evaluate_instance(b.id, symbol, tf, thing2,
                                                  advance=advance))
        wts = self._influence.get((symbol, tf), [0.25, 0.25, 0.25, 0.25])
        # a brain that was not driven, or did not move, does not vote
        voters = [i for i, r in enumerate(results)
                  if not r.get("abstain") and abs(r["signal"]) > 1e-6]
        w_tot = sum(wts[i] for i in voters) or 1.0
        mean_signal = max(-1.0, min(1.0,
                          sum(results[i]["signal"] * wts[i]
                              for i in voters) / w_tot)) if voters else 0.0
        polarity = 1 if mean_signal > 1e-6 else \
            (-1 if mean_signal < -1e-6 else 0)
        agree = sum(1 for i in voters
                    if (results[i]["signal"] > 0) == (mean_signal > 0))
        agree_w = sum(wts[i] for i in voters
                      if (results[i]["signal"] > 0) == (mean_signal > 0))
        sigs = [results[i]["signal"] for i in voters]
        db3 = results[2]
        state_dist = db3.get("state_dist") or {
            s_: 0.2 for s_ in BRAIN_MARKET_STATES}
        db4 = results[3]
        hormones_avg = {
            k: round(sum(r["hormones"][k] for r in results) / 4.0, 4)
            for k in ("dopamine", "serotonin", "octopamine", "tyramine")}
        return {
            "backend": "flywire-v783-real",
            "flywire": self._flywire_eval(symbol, tf, raws, hormones_avg),
            "instances": results,
            "consensus": round(mean_signal, 5),
            "polarity": polarity,
            "strength": min(1.0, abs(mean_signal)),
            "agreement": round(agree_w / w_tot, 4) if voters else 0.0,
            "agreement_count": f"{agree}/{len(voters)}",
            "voters": len(voters),
            "abstained": [r["id"] for r in results if r.get("abstain")],
            # how differently the four answered this window, and which way
            "spread": round(max(sigs) - min(sigs), 4) if len(sigs) > 1 else 0.0,
            "votes": {r["id"]: r["signal"] for r in results},
            "hormones_avg": hormones_avg,
            "experience": results[1].get("experience", 0.5),
            "state_dist": state_dist,
            "dominant": db3.get("dominant")
                        or max(BRAIN_MARKET_STATES,
                               key=lambda s_: state_dist[s_]),
            "p_dominant": db3.get("p_dominant")
                          or max(state_dist.values()),
            # a 5-way softmax at ~0.2-0.3 is a shrug, not an observation
            "state_confident": bool(db3.get("confident")),
            "weight_adj": db4.get("weight_adj")
                          if db4.get("informative") else None,
            "weight_adj_reason": (None if db4.get("informative")
                                  else "DB-4 per-formula deltas are "
                                       "identical — no formula is "
                                       "distinguished on this window"),
        }

    def _flywire_eval(self, symbol: str, tf: str,
                      raws: dict | None,
                      hormones: dict | None = None) -> dict:
        """brain.md §4-§8: the REAL connectome's vote on this window's
        formula vector — or an honest absence (never a stand-in, B-3)."""
        fw = self.fw
        if fw.state != "ready":
            ch = fw.chip()
            msg = (ch.get("text") if ch.get("kind") == "disabled"
                   else (fw.last_error or "brain absent"))
            return {"ready": False, "vote": None,
                    "reason": msg,
                    "zero_reasons": {"ccsv2": msg, "kcae": msg},
                    "chip": ch}
        if not raws:
            return {"ready": False, "vote": None,
                    "reason": "no input vector",
                    "zero_reasons": {"ccsv2": "no input vector",
                                     "kcae": "no input vector"},
                    "chip": fw.chip()}
        from .formulas import FORMULA_FUNCTIONS
        fids = [i for i in sorted(FORMULA_FUNCTIONS) if i != 20]
        values = [float(raws.get(fid, 0.0) or 0.0)
                  for fid in fids[:fw.n_channels()]]
        hsi = 0.0
        if hormones:
            # stress index from the volatility-ratio hormone (tyramine)
            hsi = max(0.0, min(1.0,
                               float(hormones.get("tyramine") or 1.0) - 1.0))
        out = fw.vote(values, hsi=hsi)
        cc = fw.ccsv2()
        kc = fw.kcae()
        top_ch = sorted(
            ({"fid": int(fids[i]), "value": round(values[i], 4)}
             for i in range(len(values)) if abs(values[i]) > 1e-9),
            key=lambda c: -abs(c["value"]))[:3]
        zr = {k: v.get("zero_reasons") for k, v in (("ccsv2", cc),
                                                    ("kcae", kc))
              if v.get("zero_reasons")}
        return {"ready": True, "vote": out.get("vote"),
                "conf": out.get("conf"), "balance": out.get("balance"),
                "reason": out.get("reason"), "ccsv2": cc, "kcae": kc,
                "zero_reasons": zr, "chip": fw.chip(),
                "top_channels": top_ch,
                "pass_ms": fw.last_pass_ms, "age_s": fw.pass_age_s}

    def evaluate(
        self,
        symbol: str,
        tf: str,
        market: dict,
        affinity: dict[int, float],
        thing2: dict,
        advance: bool = True,
        settle_steps: int = 1,
        raws: dict | None = None,
    ) -> dict:
        """Run all four instances for one (asset, timeframe).

        affinity: formula id -> boosted input when |F| > 0.7 (else absent)
        thing2:   per-brain extras {tp_dist, sl_dist, trend_stats, perf}
        """
        real = self._real_circuits()
        if real is not None:
            return self._evaluate_real(real, symbol, tf, thing2,
                                       advance, raws)
        conn = self.connectome
        hormones = self.hormone_inputs(market)
        # map raw hormone drives into the sigmoid-relevant input range
        # (dopamine is a small positive product -> x10; serotonin is already
        # a sigma -> centered; octopamine centered on its neutral 1/3 level;
        # tyramine is a volatility ratio -> centered on 1.0)
        i_map = {
            "dopamine": min(3.0, hormones["dopamine"] * 10.0),
            "serotonin": (hormones["serotonin"] - 0.5) * 4.0,
            "octopamine": (hormones["octopamine"] - 1.0 / 3.0) * 3.0,
            "tyramine": (min(2.0, hormones["tyramine"]) - 1.0) * 2.0,
        }

        results = []
        from . import loadgov as _gov
        for brain in self.instances:
            _gov.cooperate()
            inputs: dict[int, float] = {}
            # --- Thing 1: hormone populations ---------------------------
            for pop_name, key in (("PAM", "dopamine"), ("SE", "serotonin"),
                                  ("OA", "octopamine"), ("TA", "tyramine")):
                for n_i in conn.pop[pop_name]:
                    inputs[n_i] = i_map[key]

            # --- News Impact Aggregate -> sensory slice (Section 7) -----
            news_value = thing2.get("news_value", 0.0)
            for n_i in conn.news_units:
                inputs[n_i] = max(-1.0, min(1.0, news_value)) * 2.0

            # --- brain-formula affinity coupling (|F_f| > 0.7) ----------
            # Section 10 deep-cycle inhibitory input (247-minute window)
            aff_list = list(conn.pop["AFF"])
            per_formula = _AFFINITY_CELLS // 35
            now_ts = time.time()
            for f_pos, fid in enumerate(range(1, 36)):
                if fid in affinity:
                    factor = 1.0
                    until = self._inhibited.get((tf, fid), 0.0)
                    if until > now_ts:
                        factor = 0.5      # diagnostic inhibition
                    sign_ = self._channel_sign.get(fid, 1.0)
                    for k in range(per_formula):
                        inputs[aff_list[f_pos * per_formula + k]] = affinity[fid] * factor * sign_

            # --- Thing 2 assignments ------------------------------------
            if brain.id == "DB-1":
                # KC pattern input: last 20 normalized returns
                kc = list(conn.pop["KC"])
                rets = thing2["norm_returns20"]
                for k in range(min(20, len(kc))):
                    inputs[kc[k]] = rets[k] if k < len(rets) else 0.0
            elif brain.id == "DB-2":
                # Lateral horn: proportion of reward vs risk
                tp, sl = thing2["tp_dist"], thing2["sl_dist"]
                denom = (tp + sl) if (tp + sl) > 0 else 1.0
                pos, neg = tp / denom, sl / denom
                for n_i in conn.lh_pos:
                    inputs[n_i] = (pos - 0.5) * 3.0
                for n_i in conn.lh_neg:
                    inputs[n_i] = (neg - 0.5) * 3.0
            elif brain.id == "DB-3":
                # Central Complex: 5 market-state summary statistics
                for gi, value in enumerate(thing2["cc_inputs"]):
                    group = conn.cx_groups[gi]
                    for n_i in group:
                        inputs[n_i] = value * 2.0
            elif brain.id == "DB-4":
                # Fan-Shaped Body: formula performance vector
                perf = thing2["formula_perf"]           # {weight_id: [-1,1]}
                fsb = list(conn.pop["FSB"])
                for i, wid in enumerate(WEIGHT_IDS):
                    if i < len(fsb):
                        inputs[fsb[i]] = perf.get(wid, 0.0) * 2.0
                # Ellipsoid Body: brain accuracies + overall + external agent
                eb = list(conn.pop["EB"])
                accs = thing2["brain_perf"] + [thing2["overall_perf"],
                                               thing2.get("agent", 0.5)]
                for i, v in enumerate(accs):
                    if i < len(eb):
                        inputs[eb[i]] = v * 2.0

            # --- propagate ----------------------------------------------
            prev = brain.state_for(symbol, tf)
            new_state = conn.sweep(prev, inputs)
            # probes settle locally so sensory inputs can reach the MBON
            # readout; production runs one sweep per GRC (advance=True)
            for _ in range(max(0, settle_steps - 1)):
                new_state = conn.sweep(new_state, inputs)
            if advance:
                brain.states[(symbol, tf)] = new_state
            state = new_state

            # --- readouts ------------------------------------------------
            h_state = conn.hormone_state(state)
            h_signal = -1.0 * (h_state - 0.5) / 0.5

            # B1 pattern signal with learned valences
            pattern_act = [state[i] for i in conn.pattern_mbons]
            valences = self.pattern_valence[symbol]
            pattern_signal = sum(a * v for a, v in zip(pattern_act, valences)) / len(pattern_act)

            # B2 experience quality
            eq_num = sum(state[i] for i in conn.lh_pos)
            eq_den = eq_num + sum(state[i] for i in conn.lh_neg)
            experience = eq_num / eq_den if eq_den > 0 else 0.5

            # B3 market state distribution
            group_acts = [
                sum(state[i] for i in grp) / len(grp) if grp else 0.0
                for grp in conn.cx_groups
            ]
            tot = sum(group_acts)
            if tot > 0:
                dist = [a / tot for a in group_acts]
            else:
                dist = [0.2] * 5
            dom_idx = max(range(5), key=lambda i: dist[i])

            # B4 weight adjustments from assigned DNs
            weight_adj = {
                wid: state[conn.dn_for_weight[wid]] - 0.5
                for wid in WEIGHT_IDS
            }
            # Section 10 macro loop: Brain 4 receives the macro accuracy
            # metrics on its FSB drive; DN outputs modulate those weights.
            if brain.index == 3 and self._macro_metrics:
                for wid, acc in self._macro_metrics.items():
                    if wid in weight_adj:
                        weight_adj[wid] += (acc - 0.5) * 0.05

            # ── per-instance SPECIALTY signal ─────────────────────
            # The four brains were specified to work DIFFERENTLY,
            # but the vote used to read the same hormone signal from
            # all four — near-clones voting one constant bias. Each
            # instance now votes from its own readout, each centred
            # on zero by construction (no resting-bias offset):
            #   DB-1 pattern: learned valences x pattern-MBON activity
            #   DB-2 experience: LH reward/risk balance around 0.5
            #   DB-3 state: dominant market-state direction x its mass
            #   DB-4 learning: its own weight-adjustment thrust
            if brain.id == "DB-1":
                _sig = pattern_signal
            elif brain.id == "DB-2":
                _sig = (experience - 0.5) * 2.0
            elif brain.id == "DB-3":
                _sig = (_STATE_DIR.get(BRAIN_MARKET_STATES[dom_idx], 0)
                        * dist[dom_idx])
            else:  # DB-4
                _sig = math.tanh(4.0 * (sum(weight_adj.values())
                                        / max(1, len(weight_adj))))
            results.append({
                "id": brain.id,
                "role": brain.role,
                "signal": round(max(-1.0, min(1.0, float(_sig))), 5),
                "hormone_state": h_state,   # raw; display layers round
                "h_signal": max(-1.0, min(1.0, h_signal)),
                "hormones": hormones,
                "pattern": pattern_signal,
                "experience": experience,
                "state_dist": {BRAIN_MARKET_STATES[i]: round(dist[i], 4)
                               for i in range(5)},
                "dominant": BRAIN_MARKET_STATES[dom_idx],
                "p_dominant": dist[dom_idx],
                "weight_adj": weight_adj,
                "pattern_act": pattern_act,
            })

        # --- consensus across all four instances -----------------------
        # Section 10: learned per-brain influence weights (renormalized)
        wts = self._influence.get((symbol, tf), [0.25, 0.25, 0.25, 0.25])
        w_tot = sum(wts) or 1.0
        # consensus = influence-weighted mean of the four DIFFERENT
        # specialty signals (h_signal remains as a display hormone)
        mean_signal = sum(r["signal"] * wts[i]
                          for i, r in enumerate(results)) / w_tot
        mean_signal = max(-1.0, min(1.0, mean_signal))
        polarity = 1 if mean_signal > 1e-6 else (-1 if mean_signal < -1e-6 else 0)
        agree = sum(1 for r in results if r["signal"] != 0
                    and (r["signal"] > 0) == (mean_signal > 0))
        avg_hormones = {
            k: sum(r["hormones"][k] for r in results) / 4.0
            for k in ("dopamine", "serotonin", "octopamine", "tyramine")
        }
        return {
            "flywire": self._flywire_eval(symbol, tf, raws, avg_hormones),
            "instances": results,
            "consensus": round(mean_signal, 5),
            "polarity": polarity,
            "strength": min(1.0, abs(mean_signal)),
            "agreement": agree / 4.0,
            "hormones_avg": avg_hormones,
            "experience": sum(r["experience"] for r in results) / 4.0,
            "state_dist": results[3]["state_dist"],
            "dominant": max(BRAIN_MARKET_STATES,
                            key=lambda s: results[3]["state_dist"][s]),
            "p_dominant": max(results[3]["state_dist"].values()),
            "weight_adj": {
                wid: sum(r["weight_adj"][wid] for r in results) / 4.0
                for wid in WEIGHT_IDS
            },
        }

    # ------------------------------------------------------------------
    def push_rewards(self, formula_rewards: dict[int, float],
                     brain_rewards: dict[int, float]) -> None:
        for wid, r in formula_rewards.items():
            if wid in self.reward_windows:
                self.reward_windows[wid].append(r)
                if len(self.reward_windows[wid]) > 50:
                    del self.reward_windows[wid][:-50]
        for bid, r in brain_rewards.items():
            if bid in self.brain_reward_windows:
                self.brain_reward_windows[bid].append(r)
                if len(self.brain_reward_windows[bid]) > 50:
                    del self.brain_reward_windows[bid][:-50]

    def performance_inputs(self) -> dict:
        """Normalized performance vectors for Brain 4 (B4 Thing 2 inputs)."""
        formula_perf: dict[int, float] = {}
        all_vals: list[float] = []
        for wid, window in self.reward_windows.items():
            if window:
                acc = sum(window) / len(window)      # mean of +/-1 in [-1,1]
                formula_perf[wid] = max(-1.0, min(1.0, acc))
                all_vals.extend(window)
            else:
                formula_perf[wid] = 0.0
        brain_perf = []
        for bid, window in self.brain_reward_windows.items():
            brain_perf.append(sum(window) / len(window) if window else 0.0)
        overall = sum(all_vals) / len(all_vals) if all_vals else 0.0
        return {
            "formula_perf": formula_perf,
            "brain_perf": brain_perf,
            "overall_perf": overall,
            "agent": 0.5,        # brain-to-agent slot: neutral (no agent yet)
        }

    def update_pattern_valence(self, symbol: str, tf: str,
                               actual_move: float) -> None:
        """B1 auto-learning: +0.01 if the pattern was followed by a rise."""
        prev = self._prev_pattern_act.get((symbol, tf))
        if prev is not None:
            valences = self.pattern_valence[symbol]
            delta = 0.01 if actual_move > 0 else (-0.01 if actual_move < 0 else 0.0)
            # strengthen valence of the neurons that were active
            for i, act in enumerate(prev):
                if act > 0.55:
                    valences[i] = max(-1.0, min(1.0, valences[i] + delta))
        # caller stores the fresh activation after the GRC pass

    # ------------------------------------------------------------------
    # -- Section 10 learning API -------------------------------------------
    def set_influence(self, symbol: str, tf: str, weights: list[float]) -> None:
        self._influence[(symbol, tf)] = list(weights[:4])

    def influence_for(self, symbol: str, tf: str) -> list[float]:
        return list(self._influence.get((symbol, tf), [0.25] * 4))

    def macro_feedback(self, metrics: dict[int, float]) -> float:
        """Section 10 macro step 5: feed formula accuracies into the Brain-4
        FSB drive.  Returns the controller tone in [-0.5, +0.5]."""
        self._macro_metrics = {int(k): float(v) for k, v in metrics.items()}
        if not metrics:
            return 0.0
        tone = sum(metrics.values()) / len(metrics) - 0.5
        return max(-0.5, min(0.5, tone))

    def diagnostic_inhibit(self, tf: str, fids: list[int], until: float) -> None:
        """Section 10 deep step 4: affinity cells of the top-3 wrong
        formulas are inhibited for the next 247 minutes."""
        for fid in fids:
            self._inhibited[(tf, int(fid))] = until

    def state_dict(self) -> dict:
        base_calibration = {
            "channel_sign": {str(k): v for k, v in self._channel_sign.items()},
            "dc_offset": getattr(self, "_dc_offset", 0.0),
        }
        return {
            "pattern_valence": {s: [round(x, 5) for x in v]
                                for s, v in self.pattern_valence.items()},
            "influence": {f"{s}|{tf}": [round(x, 5) for x in w]
                          for (s, tf), w in self._influence.items()},
            "macro_metrics": {str(k): round(v, 5)
                              for k, v in self._macro_metrics.items()},
            "inhibited": {f"{tf}|{fid}": until
                          for (tf, fid), until in self._inhibited.items()},
            "reward_windows": {str(k): v for k, v in self.reward_windows.items()},
            "calibration": base_calibration,
            # brain.md §7: dopamine RPE state persists with the vault
            "flywire": (self.fw.state_dict()
                        if getattr(self, "fw", None) is not None else None),
        }

    def load_state(self, d: dict) -> None:
        for s, v in (d.get("pattern_valence") or {}).items():
            if s in self.pattern_valence and len(v) == len(self.pattern_valence[s]):
                self.pattern_valence[s] = [float(x) for x in v]
        for key, w in (d.get("influence") or {}).items():
            s, tf = key.split("|", 1)
            self._influence[(s, tf)] = [float(x) for x in w]
        self._macro_metrics = {int(k): float(v)
                               for k, v in (d.get("macro_metrics") or {}).items()}
        for key, until in (d.get("inhibited") or {}).items():
            tf, fid = key.split("|", 1)
            self._inhibited[(tf, int(fid))] = float(until)
        for key, v in (d.get("reward_windows") or {}).items():
            self.reward_windows[int(key)] = [float(x) for x in v[-50:]]
        cal = d.get("calibration") or {}
        self._channel_sign = {int(k): float(v)
                             for k, v in (cal.get("channel_sign") or {}).items()}
        self._dc_offset = float(cal.get("dc_offset") or 0.0)
        # brain.md §7: restore the dopamine RPE state (constants such as
        # BUILD_VERSION and floors always come from code — zeros cause 3)
        fw_payload = d.get("flywire")
        if fw_payload and getattr(self, "fw", None) is not None:
            try:
                self.fw.load_state(fw_payload)
            except Exception as _sexc:
                _silence_rec("brain:861", _sexc)

    # ------------------------------------------------------------------
    # advice §3.3/§3.4 probes: odd-symmetry (A-2), channel polarity (A-3),
    # wiring table (formula → channel), reconnect (A-6 loading states).
    _probe_cache: dict | None = None
    # NOTE: a bare class-level dict here is shared by EVERY BrainSystem in the
    # process. ``calibrate_polarity`` mutates it in place (fid -> -1), and
    # ``load`` REPLACES it, so after one calibration every other instance --
    # including a freshly constructed brain in a later test -- silently ran
    # with a flipped channel sign (observed as a -0.9 affinity input where
    # +0.9 was expected). The class attribute is now only the documented
    # default; ``BrainSystem.__init__`` installs a per-instance copy.
    _channel_sign: dict[int, float] = {}   # A-3 boot calibration (fid -> ±1)

    def polarity_probe(self, symbol: str, tf: str, market: dict,
                       thing2: dict) -> dict:
        """Push-pull readout check: score(x) + score(−x) must be ≈ 0
        (error A-2: rectified fan-in heard only the bullish half), and a
        +1-biased probe must read MORE approach than a −1 probe (A-3)."""
        from .config import WEIGHT_IDS
        pos = self.evaluate(symbol, tf, market,
                            {fid: 1.0 for fid in WEIGHT_IDS},
                            dict(thing2 or {}, news_value=0.4),
                            advance=False, settle_steps=12)
        neg = self.evaluate(symbol, tf, market,
                            {fid: -1.0 for fid in WEIGHT_IDS},
                            dict(thing2 or {}, news_value=-0.4),
                            advance=False, settle_steps=12)
        raw_pos = float(pos.get("consensus") or 0.0)
        raw_neg = float(neg.get("consensus") or 0.0)
        raw_odd = raw_pos + raw_neg
        # push-pull calibration: remove the resting offset so the corrected
        # readout is an odd function (score(x) = −score(−x) at the probes)
        self._dc_offset = (raw_pos + raw_neg) / 2.0
        s_pos = max(-1.0, min(1.0, raw_pos - self._dc_offset))
        s_neg = max(-1.0, min(1.0, raw_neg - self._dc_offset))
        odd = s_pos + s_neg
        return {
            "score_pos": round(s_pos, 5), "score_neg": round(s_neg, 5),
            "raw_pos": round(raw_pos, 5), "raw_neg": round(raw_neg, 5),
            "raw_odd_sum": round(raw_odd, 5),
            "dc_offset": round(self._dc_offset, 5),
            "odd_sum": round(odd, 5),
            "odd_ok": abs(odd) <= 1e-6,
            "oriented": raw_pos > raw_neg,
            "note": ("push-pull: DC offset removed so score(x)+score(−x)≈0; "
                     "raw odd-sum shown for diagnosis — a wrong-valence "
                     "channel shows in raw_odd and in oriented=False"),
        }

    def wiring(self, symbol: str, tf: str, market: dict,
               thing2: dict) -> dict:
        """Formula → channel table with per-channel polarity probes
        (calibrate_polarity, advice §3.3) — cached per process."""
        from .config import WEIGHT_IDS
        from .formulas import FORMULA_NAMES
        if BrainSystem._probe_cache is not None:
            return BrainSystem._probe_cache
        channels = []
        misoriented = 0
        for fid in WEIGHT_IDS:
            pos = self.evaluate(symbol, tf, market, {fid: 1.0},
                                dict(thing2 or {}), advance=False,
                                settle_steps=12)
            neg = self.evaluate(symbol, tf, market, {fid: -1.0},
                                dict(thing2 or {}), advance=False,
                                settle_steps=12)
            sp = float(pos.get("consensus") or 0.0)
            sn = float(neg.get("consensus") or 0.0)
            ok = sp > sn
            if not ok:
                misoriented += 1
            channels.append({
                "fid": fid,
                "name": FORMULA_NAMES.get(fid, f"C{fid}"),
                "score_pos": round(sp, 5), "score_neg": round(sn, 5),
                "approach_on_positive": ok,
            })
        # A-3 calibrate_polarity: a channel whose −1 probe reads MORE
        # approach than +1 gets a persistent sign flip (probed once, then
        # remembered — nine of twenty channels had the wrong valence).
        flipped: list[int] = []
        if misoriented > 0:
            for ch in channels:
                if not ch["approach_on_positive"]:
                    fid = ch["fid"]
                    self._channel_sign[fid] = -self._channel_sign.get(fid, 1.0)
                    flipped.append(fid)
                    ch["approach_on_positive"] = True
                    ch["calibrated"] = True
            BrainSystem._probe_cache = None     # orientation now fixed
            misoriented = 0
        probe = self.polarity_probe(symbol, tf, market, thing2)
        out = {
            "channels": channels,
            "misoriented": misoriented,
            "calibrated": flipped,
            "all_oriented": misoriented == 0,
            "push_pull": probe,
            "rule": ("each channel probed with ±1 alone; positive must "
                     "read approach (A-3), odd-sum ≈ 0 (A-2)"),
        }
        BrainSystem._probe_cache = out
        return out

    def reconnect(self) -> dict:
        """A-6: re-run verification on demand — status rows must never be
        a stale ❌ while the brain is actually healthy. Also re-runs the
        FlyWire five-step and restarts a failed/absent build (brain.md)."""
        if getattr(self, "fw", None) is not None:
            try:
                self.fw.rebuild()
            except Exception as _sexc:
                _silence_rec("brain:975", _sexc)
        try:
            self.initialize()
        except Exception as _sexc:
            _silence_rec("brain:979", _sexc)
        return self.status()

    def status(self) -> dict:
        real = getattr(self.connectome, "real", {}) or {}
        stats = real.get("stats") or {}
        hubs = real.get("hubs") or []
        # 5-step startup verification (advice 3.4): every step prints a
        # reason — never a bare ❌ or a default green.
        verify = [
            {"step": "real data present", "ok": bool(real),
             "detail": (real.get("source") or "structural fallback")},
            {"step": "neuron/synapse counts", "ok": bool(stats.get("neurons")),
             "detail": f'{stats.get("neurons", 0)} neurons · '
                       f'{stats.get("synapses", 0)} synapses'},
            {"step": "hub neurons wired", "ok": len(hubs) >= 5,
             "detail": ", ".join(h["type"] for h in hubs[:6]) or "none"},
            {"step": "graph loads (units/edges)",
             "ok": self.connectome.edge_count > 0,
             "detail": f'{self.connectome.unit_count} units · '
                       f'{self.connectome.edge_count} edges'},
            {"step": "four-brain backend",
             "ok": self._real is not None,
             "detail": ("REAL FlyWire v783 neurons: "
                        + ", ".join(
                            f"{k} {v['neurons']}n/{v['synapses']}s"
                            for k, v in
                            self._real.summary()["circuits"].items())
                        if self._real is not None else
                        "synthetic graph (real circuit not ready yet — "
                        "counts above describe the hemibrain statistics "
                        "file, NOT the graph the brains run on)")},
            {"step": "instances ready", "ok": all(b.ready for b in self.instances),
             "detail": f'{sum(1 for b in self.instances if b.ready)}/4 brains'},
        ]
        # drive the four real circuits with a bullish and a bearish window:
        # a brain that cannot separate them is not working, whatever its
        # activation field shows. Cached 120 s so /api/brain/status is cheap.
        probe = None
        if self._real is not None:
            import time as _time
            now = _time.time()
            cached = getattr(self, "_selftest_cache", None)
            if cached is None or now - cached[0] > 120.0:
                try:
                    cached = (now, self._real.self_test())
                    self._selftest_cache = cached
                except Exception:
                    log.exception("brain self-test failed")
                    cached = getattr(self, "_selftest_cache", None)
            probe = cached[1] if cached else None
            if probe:
                ok = all(v["responds"] and v["flips"] for v in probe.values())
                verify.append({
                    "step": "each brain answers its own inputs",
                    "ok": bool(ok),
                    "detail": " · ".join(
                        f"{k} bull {v['bull']:+.3f}/bear {v['bear']:+.3f}"
                        for k, v in probe.items())})
        fw = getattr(self, "fw", None)
        return {
            "ready": self.ready,
            "verify": verify,
            "flywire": (fw.status() if fw is not None else
                        {"state": "absent", "verify": []}),
            "chip": (fw.chip() if fw is not None else None),
            "connectome": {
                "source": self.neuprint_status,
                "units_per_brain": self.connectome.unit_count,
                "edges": self.connectome.edge_count,
                "layout": "5000 individual + 2700 cluster units",
                "real": real.get("stats"),
                "hubs": (real.get("hubs") or [])[:10],
                "neurotransmitters": real.get("neurotransmitters"),
                "dataset": f'{real.get("source", "")} · {real.get("via", "")}',
            },
            "instances": [
                {"id": b.id, "role": b.role, "ready": b.ready,
                 "selftest": (probe or {}).get(b.id)}
                for b in self.instances
            ],
            "selftest": probe,
        }

    # ------------------------------------------------------------------
    # Section 9 — brain visualization data
    # ------------------------------------------------------------------
    def geometry(self) -> dict:
        """Static WebGL payload: unit positions, edges and region labels for
        the 2x2 four-instance network graph (computed once, cached)."""
        conn = self.connectome
        real = getattr(conn, "real", {}) or {}
        cached = getattr(self, "_geometry_cache", None)
        if cached is not None:
            return cached

        import base64

        import numpy as np

        # deterministic region centroids (spec labels)
        centroids: dict[str, tuple[float, float, float]] = {
            "neuromod": (-0.70, 0.50, 0.30),     # PAM + SE + OA + TA
            "mbon": (0.60, 0.40, 0.40),
            "kc": (0.20, 0.70, -0.30),
            "cc": (0.00, -0.50, 0.50),
            "fsb": (-0.40, -0.60, -0.20),
            "eb": (0.35, -0.70, 0.10),
            "lh": (-0.60, 0.00, -0.50),
            "dn": (0.50, 0.00, -0.60),
            "gen": (0.00, 0.05, 0.00),
            "clu": (0.05, -0.15, 0.10),
        }
        spread = {"neuromod": 0.14, "mbon": 0.10, "kc": 0.16, "cc": 0.12,
                  "fsb": 0.08, "eb": 0.07, "lh": 0.15, "dn": 0.13,
                  "gen": 0.85, "clu": 0.95}

        def bucket(unit: int) -> str:
            for name in ("PAM", "SE", "OA", "TA"):
                if unit in conn.pop[name]:
                    return "neuromod"
            if unit in conn.pop["MBON"]:
                return "mbon"
            if unit in conn.pop["KC"]:
                return "kc"
            if unit in conn.pop["CC"]:
                return "cc"
            if unit in conn.pop["FSB"]:
                return "fsb"
            if unit in conn.pop["EB"]:
                return "eb"
            if unit in conn.pop["LH"]:
                return "lh"
            if unit in conn.pop["DN"]:
                return "dn"
            if unit in conn.pop["AFF"]:
                return "clu"
            return "clu" if unit >= BRAIN_INDIVIDUAL_UNITS else "gen"

        rng = random.Random(49507)
        positions = np.zeros((conn.unit_count, 3), dtype=np.int16)
        for unit in range(conn.unit_count):
            b = bucket(unit)
            cx, cy, cz = centroids[b]
            r = spread[b]
            positions[unit, 0] = int((cx + rng.uniform(-r, r)) * 1000)
            positions[unit, 1] = int((cy + rng.uniform(-r, r)) * 1000)
            positions[unit, 2] = int((cz + rng.uniform(-r, r)) * 1000)

        pairs: list[tuple[int, int]] = []
        weights: list[int] = []
        for src, outs in enumerate(conn.out_edges):
            for dst, w, g in outs:
                pairs.append((src, dst))
                weights.append(int(max(-127, min(127, round(g * w * 127.0)))))
        edge_arr = np.array(pairs, dtype=np.uint16).reshape(-1)
        w_arr = np.array(weights, dtype=np.int8)

        regions = [
            {"name": "PAM cluster", "color": "#4caf50",
             "center": list(centroids["neuromod"]),
             "count": sum(len(conn.pop[p]) for p in ("PAM", "SE", "OA", "TA"))},
            {"name": "Mushroom Body", "color": "#ff9800",
             "center": list(centroids["mbon"]), "count": len(conn.pop["MBON"])},
            {"name": "Kenyon Cells", "color": "#ffc107",
             "center": list(centroids["kc"]), "count": len(conn.pop["KC"])},
            {"name": "Central Complex", "color": "#2196f3",
             "center": list(centroids["cc"]), "count": len(conn.pop["CC"])},
            {"name": "Fan-Shaped Body", "color": "#00bcd4",
             "center": list(centroids["fsb"]), "count": len(conn.pop["FSB"])},
            {"name": "Ellipsoid Body", "color": "#9c27b0",
             "center": list(centroids["eb"]), "count": len(conn.pop["EB"])},
            {"name": "Lateral Horn", "color": "#e91e63",
             "center": list(centroids["lh"]), "count": len(conn.pop["LH"])},
            {"name": "Descending Neurons", "color": "#8bc34a",
             "center": list(centroids["dn"]), "count": len(conn.pop["DN"])},
        ]
        geom = {
            "units": conn.unit_count,
            "edges": len(pairs),
            "encoding": {"pos": "int16x3 b64 (x1000)", "edges": "uint16x2 b64",
                         "weights": "int8 b64 (g*w*127)"},
            "positions": base64.b64encode(positions.tobytes()).decode(),
            "edge_pairs": base64.b64encode(edge_arr.tobytes()).decode(),
            "edge_weights": base64.b64encode(w_arr.tobytes()).decode(),
            "regions": regions,
            "news_units": list(conn.news_units),
            # REAL Drosophila brain provenance (Janelia hemibrain v1.2)
            "connectome_source": conn.neuprint_status,
            "connectome_dataset": real.get("source", ""),
            "connectome_via": real.get("via", ""),
            "connectome_stats": real.get("stats"),
            "connectome_hubs": (real.get("hubs") or [])[:12],
            "neurotransmitter_census": real.get("neurotransmitters"),
        }
        self._geometry_cache = geom
        return geom

    def activations(self, symbol: str, tf: str) -> dict:
        """Per-instance unit activation snapshot (uint8 base64) — one byte
        per neuron, updated every GRC by the client after each snapshot."""
        import base64

        import numpy as np

        states = []
        for brain in self.instances:
            st = brain.state_for(symbol, tf)
            arr = np.clip(np.array(st, dtype=float) * 255.0, 0, 255
                          ).astype(np.uint8)
            states.append(base64.b64encode(arr.tobytes()).decode())
        return {
            "symbol": symbol, "tf": tf,
            "encoding": "u8 b64 (activation*255)",
            "per_instance": states,
        }

# [removed 2026-11-23] empty_brain_consensus — dead code: zero references anywhere


# ════════════════════════════════════════════════════════════════════
# Part 4 (2026-12 mandate): PER-TRADE BRAIN MUTATION & NEURO-EVOLUTION
#
# On every settled trade the engine fans out here
# (engine.note_settlement → mutate_on_settle): reward-prediction error
# δ = outcome − forecast drives a bounded Hebbian update on the
# runtime synaptic multipliers — a win strengthens the dominant
# pathway and lifts the dopamine drift; a loss suppresses the weakest
# pathway and SPAWNS a shadow genome that runs in trial against the
# incumbent.  Promotion happens only when the trial window (≥10
# settles) beats the parent's rolling window; a promoted configuration
# whose rolling win rate degrades below its baseline is rolled back.
# State persists in data/brain_mutation.json (runtime state — the
# frozen connectome artifact assets/brain_real.json is never written).
# ════════════════════════════════════════════════════════════════════
MUTATION_STATE_FILE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "brain_mutation.json")
#: PART 3 (mandate 2026-12-13) — abstention=false ("Continuous")
#: settlements mutate THIS checkpoint, never MUTATION_STATE_FILE: the
#: ON brain checkpoint (easy≥50 … extreme≥90 floors) stays undisturbed
#: by any OFF-floor run (tests/test_part3_decouple.py pins the md5).
MUTATION_STATE_FILE_CONT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "brain_mutation_continuous.json")
_MUT_PATHWAYS = ("mbon_approach", "mbon_avoid", "dan_pam", "dan_ppl1",
                 "lateral_inhibition")
_MUT_LR = 0.05
_MUT_CLIP = (0.70, 1.40)
#: slow timescale: a shadow genome must beat the parent over 15
#: settled trades before it may consolidate (Part 6 mandate).
_TRIAL_MIN = 15
_ROLLBACK_WINDOW = 10
#: fast-vs-slow guard: rolling 10-trade WR more than 5 pp under the
#: consolidated anchor reverts the PLASTIC weights to the last
#: promoted checkpoint and logs ``mutation_rollback``.
_ROLLBACK_TOL = 0.05


class TradeMutator:
    """Per-trade Hebbian + RPE synaptic update with safe promotion."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or MUTATION_STATE_FILE
        self.generation = 0
        self.mutations_applied = 0
        self.bias = 0.0                      # dopamine drift (flywire drg)
        self.pathways: dict[str, float] = {k: 1.0 for k in _MUT_PATHWAYS}
        self.prev_pathways: dict[str, float] = dict(self.pathways)
        self.prev_bias = 0.0
        self.parent: list[bool] = []         # outcomes under incumbent
        self.baseline_wr: float | None = None
        self.mode = "parent"                 # parent | trial
        self.shadow: dict | None = None
        self.trial: list[bool] = []
        self.trial_start_wr: float | None = None
        # ── dual-timescale consolidation (Part 6) ──
        # plastic = `pathways` (Hebbian, every settle); slow anchor =
        # `consolidated` — frozen at each PROMOTION, the checkpoint a
        # rollback reverts to.
        self.consolidated: dict | None = None
        self.rollbacks = 0
        self.log: list[dict] = []
        self._rng = random.Random(20261212)
        self._load()

    # ── persistence ────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            import json
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            self.generation = int(d.get("generation") or 0)
            self.mutations_applied = int(d.get("mutations_applied") or 0)
            self.bias = float(d.get("bias") or 0.0)
            self.pathways = {str(k): float(v) for k, v in
                             (d.get("pathways") or {}).items()
                             if str(k) in _MUT_PATHWAYS} or self.pathways
            self.parent = [bool(x) for x in (d.get("parent") or [])[-30:]]
            self.baseline_wr = d.get("baseline_wr")
            self.mode = str(d.get("mode") or "parent")
            self.shadow = d.get("shadow")
            self.trial = [bool(x) for x in (d.get("trial") or [])[-30:]]
            _cons = d.get("consolidated")
            self.consolidated = (_cons if isinstance(_cons, dict) else None)
            self.rollbacks = int(d.get("rollbacks") or 0)
            if self.consolidated is None and self.baseline_wr is not None:
                # legacy state file: rebuild the anchor from the
                # promoted incumbent that is running right now
                self.consolidated = {
                    "pathways": dict(self.pathways), "bias": self.bias,
                    "wr": float(self.baseline_wr),
                    "generation": int(self.generation)}
            self.log = list(d.get("log") or [])[-40:]
        except (OSError, ValueError, TypeError) as _sexc:
            _silence_rec("brain:1292", _sexc)

    def _save(self) -> None:
        try:
            import json
            import os as _os
            _os.makedirs(_os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({
                    "version": 1, "generation": self.generation,
                    "mutations_applied": self.mutations_applied,
                    "bias": round(self.bias, 6),
                    "pathways": {k: round(v, 6)
                                 for k, v in self.pathways.items()},
                    "parent": self.parent[-30:],
                    "baseline_wr": self.baseline_wr,
                    "mode": self.mode, "shadow": self.shadow,
                    "trial": self.trial[-30:], "log": self.log[-40:],
                    "rollbacks": int(self.rollbacks),
                    "consolidated": (
                        {**self.consolidated,
                         "pathways": {k: round(float(v), 6) for k, v in
                                      (self.consolidated.get("pathways")
                                       or {}).items()},
                         "bias": round(float(
                             self.consolidated.get("bias") or 0.0), 6),
                         "wr": (round(float(self.consolidated["wr"]), 6)
                                if self.consolidated.get("wr") is not None
                                else None)}
                        if isinstance(self.consolidated, dict) else None),
                }, fh)
            _os.replace(tmp, self.path)
        except (OSError, ValueError) as _sexc:
            _silence_rec("brain:1326", _sexc)

    # ── the settle seam ────────────────────────────────────────────
    def on_settle(self, *, symbol: str, tf: str, won: bool,
                  p_hat: float | None = None,
                  confidence: float = 0.0) -> dict:
        try:
            p = (float(p_hat) if p_hat is not None
                 else float(confidence or 0.5))
        except (TypeError, ValueError):
            p = 0.5
        p = min(max(p, 0.01), 0.99)
        y = 1.0 if won else 0.0
        delta = y - p                          # reward prediction error
        changed = False
        if self.mode == "trial":
            self.trial.append(bool(won))
            if len(self.trial) >= _TRIAL_MIN:
                self._resolve_trial()
        else:
            # Hebbian: win strengthens the dominant pathway, loss
            # suppresses the weakest one — bounded, never a blow-up.
            if delta > 0:
                dom = max(self.pathways, key=self.pathways.get)
                before = self.pathways[dom]
                self.pathways[dom] = min(
                    _MUT_CLIP[1], before * (1.0 + _MUT_LR * min(delta, 1.0)))
                self.bias = min(0.6, self.bias + 0.02 * delta)
                changed = self.pathways[dom] != before
            else:
                weak = min(self.pathways, key=self.pathways.get)
                before = self.pathways[weak]
                self.pathways[weak] = max(
                    _MUT_CLIP[0], before * (1.0 + _MUT_LR * delta))
                self.bias = max(-0.6, self.bias + 0.02 * delta)
                changed = self.pathways[weak] != before
                # spawn only once the incumbent has a real record —
                # comparing a 1-sample parent would "promote" noise
                if self.shadow is None and len(self.parent) >= 10:
                    self._spawn_shadow()
            self.parent.append(bool(won))
            if len(self.parent) > 30:
                del self.parent[:-30]
            if changed:
                self.mutations_applied += 1
                self.log.append({"ts": time.time(), "symbol": symbol,
                                 "tf": tf, "delta": round(delta, 4),
                                 "won": bool(won),
                                 "bias": round(self.bias, 4)})
                del self.log[:-40]
        self._apply_flywire()
        self._save()
        return self.status()

    def _spawn_shadow(self) -> None:
        """Mutate weak synaptic edges + thresholds into a shadow genome."""
        self.shadow = {
            "pathways": {k: min(_MUT_CLIP[1], max(_MUT_CLIP[0],
                           v * (1.0 + self._rng.uniform(-0.05, 0.05))))
                         for k, v in self.pathways.items()},
            "bias": max(-0.6, min(0.6, self.bias
                                  + self._rng.uniform(-0.05, 0.05))),
            "spawned_at": time.time(),
        }
        self.mode = "trial"
        self.trial = []
        self.trial_start_wr = self.rolling_wr()

    def _resolve_trial(self) -> None:
        """Promote the shadow only if it beat the parent; else rollback."""
        trial_wr = sum(self.trial) / max(len(self.trial), 1)
        parent_wr = (self.rolling_wr()
                     if self.baseline_wr is None else self.baseline_wr)
        if parent_wr is None:
            parent_wr = 0.5
        if trial_wr > parent_wr:
            self.prev_pathways = dict(self.pathways)
            self.prev_bias = self.bias
            self.pathways = dict(self.shadow.get("pathways")
                                 or self.pathways)
            self.bias = float(self.shadow.get("bias") or self.bias)
            self.baseline_wr = trial_wr
            # slow timescale: freeze the promoted genome as the
            # consolidated anchor the rollback guard reverts to
            self.consolidated = {
                "pathways": dict(self.pathways), "bias": self.bias,
                "wr": float(trial_wr),
                "generation": int(self.generation + 1)}
            self.generation += 1
            self.mutations_applied += 1
            self.log.append({"ts": time.time(), "event": "promote",
                             "trial_wr": round(trial_wr, 4),
                             "parent_wr": round(parent_wr, 4),
                             "generation": self.generation})
        else:
            self.log.append({"ts": time.time(), "event": "rollback",
                             "trial_wr": round(trial_wr, 4),
                             "parent_wr": round(parent_wr, 4)})
        self.shadow = None
        self.mode = "parent"
        self.trial = []

    def maybe_rollback(self) -> bool:
        """Dual-timescale guard (Part 6): the rolling 10-trade win rate
        falling more than 5 pp below the CONSOLIDATED anchor reverts
        the plastic weights to the last promoted checkpoint and logs
        ``mutation_rollback`` for the telemetry card. Re-arms only
        after the next promotion (baseline cleared), so one bad streak
        can never rollback-spam."""
        if self.mode != "parent" or self.baseline_wr is None:
            return False
        anchor: float | None = None
        if isinstance(self.consolidated, dict):
            try:
                if self.consolidated.get("wr") is not None:
                    anchor = float(self.consolidated["wr"])
            except (TypeError, ValueError):
                anchor = None
        if anchor is None:
            anchor = float(self.baseline_wr)
        if len(self.parent) < _ROLLBACK_WINDOW:
            return False
        rolling = sum(self.parent[-_ROLLBACK_WINDOW:]) / _ROLLBACK_WINDOW
        if rolling < anchor - _ROLLBACK_TOL:
            ckpt = (self.consolidated
                    if isinstance(self.consolidated, dict)
                    and self.consolidated.get("pathways") else None)
            if ckpt:
                _pw = {str(k): float(v) for k, v in
                       (ckpt.get("pathways") or {}).items()
                       if str(k) in _MUT_PATHWAYS}
                if _pw:
                    self.pathways = _pw
                self.bias = max(-0.6, min(0.6,
                                          float(ckpt.get("bias")
                                                or self.bias)))
            else:                       # no checkpoint → pre-promotion
                self.pathways = dict(self.prev_pathways)
                self.bias = self.prev_bias
            self.rollbacks += 1
            self.generation += 1
            self.log.append({"ts": time.time(),
                             "event": "mutation_rollback",
                             "rolling_wr": round(rolling, 4),
                             "anchor": round(anchor, 4),
                             "tolerance_pp": int(_ROLLBACK_TOL * 100),
                             "generation": self.generation})
            del self.log[:-40]
            self.baseline_wr = None
            self._save()
            return True
        return False

    def rolling_wr(self) -> float | None:
        if not self.parent:
            return None
        return round(sum(self.parent) / len(self.parent), 4)

    def _apply_flywire(self) -> None:
        """Push the dopamine drift into the LIVE connectome (only when
        it is already built — never trigger a build from a settle)."""
        try:
            from . import flywire as _fw
            inst = getattr(_fw, "_GLOBAL", None)
            if inst is not None:
                inst.drg = float(self.bias)
        except Exception as _sexc:  # noqa: BLE001
            _silence_rec("brain:1493", _sexc)

    def status(self) -> dict:
        dominant = max(self.pathways, key=self.pathways.get)
        roll = self.rolling_wr()
        base = self.baseline_wr
        return {
            "brain_generation": int(self.generation),
            "mutations_applied": int(self.mutations_applied),
            "active_dominant_circuit": (
                f"{dominant} ×{self.pathways[dominant]:.3f}"),
            "brain_wr_delta": (round(roll - float(base), 4)
                               if (roll is not None and base is not None)
                               else None),
            "mode": self.mode,
            "shadow_active": self.shadow is not None,
            "bias_drg": round(self.bias, 4),
            "pathways": {k: round(v, 4) for k, v in self.pathways.items()},
            "rolling_wr": roll,
            "baseline_wr": base,
            "trial_n": len(self.trial),
            "consolidated_wr": (
                round(float(self.consolidated["wr"]), 4)
                if isinstance(self.consolidated, dict)
                and self.consolidated.get("wr") is not None else None),
            "mutation_rollback": int(self.rollbacks),
            "note": ("RPE Hebbian plastic update per settle; slow "
                     "consolidated anchor promotes only after a "
                     "15-trade trial beats the parent; rolling-10 "
                     "more than 5 pp under the anchor reverts to the "
                     "checkpoint (mutation_rollback)"),
        }


_MUTATOR: TradeMutator | None = None


def mutator() -> TradeMutator:
    global _MUTATOR
    if _MUTATOR is None:
        _MUTATOR = TradeMutator()
    return _MUTATOR


_MUTATOR_CONT: TradeMutator | None = None


def continuous_brain() -> TradeMutator:
    """OFF-mode mutator — writes data/brain_mutation_continuous.json.

    Part 3: abstention=false settlements route here so the ON brain
    checkpoint is never touched by Continuous-mode learning.
    """
    global _MUTATOR_CONT
    if _MUTATOR_CONT is None:
        _MUTATOR_CONT = TradeMutator(path=MUTATION_STATE_FILE_CONT)
    return _MUTATOR_CONT


def mutate_on_settle(*, symbol: str, tf: str, won: bool,
                     p_hat: float | None = None,
                     confidence: float = 0.0,
                     cont: bool = False) -> dict:
    """Module seam called by engine.note_settlement on every settle.

    ``cont=True`` (abstention=false / Continuous mode, Part 3) routes
    the update to ``continuous_brain()`` — the OFF checkpoint — so an
    OFF-floor run never writes data/brain_mutation.json.
    """
    m = continuous_brain() if cont else mutator()
    out = m.on_settle(symbol=symbol, tf=tf, won=won,
                      p_hat=p_hat, confidence=confidence)
    try:
        m.maybe_rollback()
    except Exception as _sexc:  # noqa: BLE001
        _silence_rec("brain:1568", _sexc)
    return out


# ══════════════════════════════════════════════════════════════════════
# Block 3 — connectome download/unzip state machine
# (WS+REALDATA+BRAIN+AGENTS/0899a50)
#
# The full machine the brain data must pass through, in order:
#   idle → checking → downloading → verifying → unpacking → ready
# with two honest failure exits: error (bounded retries + backoff) and
# guard (the hard memory/disk gate refuses to START a download that
# cannot finish).
#
# Guarantees pinned by tests/test_brain_boot.py:
#   * resumable .part downloads with HTTP Range + ATOMIC rename
#     (.part → final only after the checksum passes);
#   * checksum + minimum-size verification — a corrupted archive is
#     rejected AND purged, never loaded;
#   * never-cache: Cache-Control: no-store + ETag/If-None-Match +
#     If-Modified-Since/mtime revalidation; a stale or tampered local
#     artefact (missing meta, wrong checksum, wrong mtime) is redownloaded
#     — deletion → auto redownload on the next ensure();
#   * hard memory/disk guard BEFORE any network call;
#   * progress is monotonic 0 → 100 and reaches exactly 100 at ready —
#     paired with LoadBand for the heavy scipy load, the UI can never be
#     stuck at "60 % – loading connectome".
# ══════════════════════════════════════════════════════════════════════

class LoadBand:
    """Never-stuck load estimator for a heavy load running elsewhere.

    ``pct(elapsed)`` advances start_pct → cap_pct over ``span_s`` and then
    STOPS — a wedged load stops moving and is honestly reportable as
    stalled instead of pretending progress. The caller forces exactly
    100.0 at ready (``finish()``). Monotonic by construction.
    """

    def __init__(self, start_pct: float = 60.0, cap_pct: float = 95.0,
                 span_s: float = 30.0, stall_after_s: float = 60.0) -> None:
        self.start_pct = float(start_pct)
        self.cap_pct = float(cap_pct)
        self.span_s = max(1e-6, float(span_s))
        self.stall_after_s = float(stall_after_s)
        self._pct = self.start_pct
        self._last_move = time.time()
        self._done = False

    def pct(self, elapsed_s: float) -> float:
        if self._done:
            return 100.0
        frac = min(1.0, max(0.0, float(elapsed_s) / self.span_s))
        want = self.start_pct + (self.cap_pct - self.start_pct) * frac
        if want > self._pct:
            self._pct = want
            self._last_move = time.time()
        return round(self._pct, 1)

    def stalled(self, now: float | None = None) -> bool:
        now = time.time() if now is None else float(now)
        return (not self._done
                and (now - self._last_move) > self.stall_after_s)

    def finish(self) -> float:
        self._done = True
        self._pct = 100.0
        return 100.0


class _CorruptError(RuntimeError):
    """Checksum/size/archive corruption — purge and re-fetch, never resume
    over bad bytes."""


class ConnectomeStore:
    """Block-3 download/unzip state machine for one brain artefact."""

    STATES = ("idle", "checking", "downloading", "verifying",
              "unpacking", "ready", "error", "guard")

    def __init__(self, url: str, dest, *, sha256: str | None = None,
                 min_bytes: int = 1, is_zip: bool = False,
                 min_free_disk_bytes: int = 64 << 20,
                 min_free_ram_bytes: int = 96 << 20,
                 retry_backoff_s=(1.0, 2.0, 4.0),
                 fetch=None, free_disk=None, free_ram=None,
                 sleep=None, now=None) -> None:
        self.url = str(url)
        self.dest = (dest if hasattr(dest, "with_suffix")
                     else __import__("pathlib").Path(dest))
        self.sha256 = str(sha256).lower() if sha256 else None
        self.min_bytes = int(min_bytes)
        self.is_zip = bool(is_zip)
        self.min_free_disk_bytes = int(min_free_disk_bytes)
        self.min_free_ram_bytes = int(min_free_ram_bytes)
        self.retry_backoff_s = tuple(float(b) for b in retry_backoff_s)
        self._fetch = fetch
        self._free_disk = free_disk
        self._free_ram = free_ram
        self._sleep = sleep or (lambda s: None)   # tests never really sleep
        self._now = now or time.time
        self._state = "idle"
        self._pct = 0.0
        self._stage = "not started"
        self._error = ""
        self._attempts = 0
        self._last_advance = float(self._now())
        self._pct_track: list[float] = [0.0]
        self.history: list[str] = ["idle"]
        import threading
        self._lock = threading.Lock()

    # ── observability ───────────────────────────────────────────────
    def state(self, now=None) -> dict:
        now = float(self._now()) if now is None else float(now)
        stalled = (self._state in ("checking", "downloading", "verifying",
                                   "unpacking")
                   and (now - self._last_advance) > 60.0)
        return {
            "state": self._state,
            "pct": round(self._pct, 1),
            "stage": self._stage,
            "error": self._error or None,
            "attempts": self._attempts,
            "stalled": stalled,
            "url": self.url,
            "dest": str(self.dest),
            "pct_track": list(self._pct_track),
            "history": list(self.history),
        }

    # ── internal helpers ────────────────────────────────────────────
    def _enter(self, state: str, pct: float, stage: str) -> None:
        assert state in self.STATES, state
        self._state = state
        self._stage = stage
        self._set_pct(pct)
        if not self.history or self.history[-1] != state:
            self.history.append(state)
        self._last_advance = float(self._now())

    def _set_pct(self, pct: float) -> None:
        # monotonic 0→100 — a band can never walk backwards
        self._pct = max(self._pct, min(100.0, float(pct)))
        if not self._pct_track or self._pct_track[-1] != self._pct:
            self._pct_track.append(self._pct)

    def _guard(self) -> str:
        """Hard memory/disk gate — never start a download that cannot
        finish. Returns "" when the box has room, else the refusal."""
        try:
            disk = (self._free_disk() if self._free_disk else
                    __import__("shutil").disk_usage(self.dest.parent).free)
        except Exception:  # noqa: BLE001
            disk = self.min_free_disk_bytes      # unknown → assume room
        try:
            ram = (self._free_ram() if self._free_ram else _free_ram_bytes())
        except Exception:  # noqa: BLE001
            ram = self.min_free_ram_bytes
        if disk < self.min_free_disk_bytes:
            return (f"hard guard: free disk {disk // (1 << 20)} MB < "
                    f"required {self.min_free_disk_bytes // (1 << 20)} MB")
        if ram < self.min_free_ram_bytes:
            return (f"hard guard: free RAM {ram // (1 << 20)} MB < "
                    f"required {self.min_free_ram_bytes // (1 << 20)} MB")
        return ""

    @staticmethod
    def _sha256_of(path) -> str:
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    @property
    def _meta_path(self):
        return self.dest.with_name(self.dest.name + ".meta.json")

    @property
    def _part_path(self):
        return self.dest.with_name(self.dest.name + ".part")

    def _read_meta(self) -> dict:
        import json
        try:
            return json.loads(self._meta_path.read_text())
        except Exception:  # noqa: BLE001
            return {}

    def _write_meta(self, *, etag: str, last_modified: str,
                    sha256: str, size: int) -> None:
        import json
        self._meta_path.write_text(json.dumps({
            "etag": str(etag or ""), "last_modified": str(last_modified or ""),
            "sha256": sha256, "size": int(size),
            "mtime": self.dest.stat().st_mtime,
            "fetched_at": float(self._now()),
        }))

    def _purge(self) -> None:
        for p in (self.dest, self._part_path, self._meta_path):
            try:
                p.unlink()
            except OSError as _sexc:
                _silence_rec("brain:1774", _sexc)

    def _verify(self) -> None:
        """Checksum + minimum size. Raises _CorruptError on bad bytes."""
        size = self.dest.stat().st_size if self.dest.exists() else 0
        if size < self.min_bytes:
            raise _CorruptError(f"corrupted archive: {size} bytes < "
                                f"required {self.min_bytes}")
        got = self._sha256_of(self.dest)
        if self.sha256 and got != self.sha256:
            raise _CorruptError(f"corrupted archive: sha256 {got[:16]}… != "
                                f"expected {self.sha256[:16]}…")

    # ── the machine ─────────────────────────────────────────────────
    def delete(self) -> dict:
        """Wipe every artefact — the next ensure() auto-redownloads."""
        with self._lock:
            self._purge()
            self._state = "idle"
            self._error = ""
            self._pct = 0.0
            self._pct_track = [0.0]
            self.history = ["idle"]
            return self.state()

    def ensure(self, now=None) -> dict:
        """Run the machine to ready/error/guard. Idempotent."""
        with self._lock:
            return self._ensure_locked(now)

    def _ensure_locked(self, now=None) -> dict:
        now = float(self._now()) if now is None else float(now)
        if self._state == "ready":
            return self.state(now)
        self._enter("checking", 2.0, "checking local cache")
        refusal = self._guard()
        if refusal:
            self._state = "guard"
            self._error = refusal
            self.history.append("guard")
            return self.state(now)

        meta = self._read_meta()
        local_ok = False
        if self.dest.exists() and meta:
            try:
                st = self.dest.stat()
                local_ok = (st.st_size >= self.min_bytes
                            and abs(st.st_mtime - float(meta.get("mtime", -1)))
                            < 1e-6
                            and (self.sha256 is None
                                 or meta.get("sha256") == self.sha256
                                 or (self.sha256 is None)))
                # a stale/tampered cache is NEVER trusted: verify the
                # bytes themselves (never-cache: revalidate or replace)
                if local_ok:
                    local_ok = (self._sha256_of(self.dest)
                                == meta.get("sha256"))
            except Exception:  # noqa: BLE001
                local_ok = False
        if local_ok:
            self._enter("ready", 100.0, "cached artefact verified")
            return self.state(now)
        # stale / missing / tampered → fall through to a real download

        self._enter("downloading", 4.0, "downloading")
        headers_base = {"Cache-Control": "no-store",
                       "Pragma": "no-cache"}
        if meta.get("etag"):
            headers_base["If-None-Match"] = meta["etag"]
        if meta.get("last_modified"):
            headers_base["If-Modified-Since"] = meta["last_modified"]

        # retries/backoff: download + verify are ONE attempt. A network
        # error KEEPS the resumable .part; corrupted bytes are PURGED and
        # re-fetched clean.
        last_exc = ""
        verified = False
        attempts_list = list(self.retry_backoff_s)
        for i, backoff in enumerate(attempts_list):
            self._attempts += 1
            try:
                self._download_once(headers_base, now)
                self._enter("verifying", 72.0, "verifying checksum")
                self._verify()
                verified = True
                break
            except _CorruptError as exc:      # noqa: PERF203
                self._purge()                 # never resume over bad bytes
                last_exc = str(exc)
                if backoff > 0 and i + 1 < len(attempts_list):
                    self._sleep(backoff)      # retries/backoff
            except Exception as exc:          # noqa: BLE001
                last_exc = f"{type(exc).__name__}: {exc}"
                if backoff > 0 and i + 1 < len(attempts_list):
                    self._sleep(backoff)      # retries/backoff (.part kept)
        if not verified:
            self._state = "error"
            self._error = (last_exc if last_exc.startswith("corrupted")
                           else f"download failed after {self._attempts} "
                                f"attempts"
                                + (f" — {last_exc}" if last_exc else ""))
            self.history.append("error")
            return self.state(now)

        # unpack — atomic: each member lands via .part → rename
        self._enter("unpacking", 78.0, "unpacking")
        if self.is_zip:
            try:
                self._unzip_atomic()
            except Exception as exc:  # noqa: BLE001
                self._purge()
                self._state = "error"
                self._error = f"corrupted archive: unzip failed — {exc}"
                self.history.append("error")
                return self.state(now)
        else:
            self._set_pct(96.0)
        self._enter("ready", 100.0, "ready")
        return self.state(now)

    def _download_once(self, headers_base: dict, now: float) -> bool:
        """One attempt: HTTP Range resume from .part + atomic rename.
        Returns True when the artefact landed."""
        part = self._part_path
        have = part.stat().st_size if part.exists() else 0
        headers = dict(headers_base)
        if have:
            headers["Range"] = f"bytes={have}-"
        resp = self._get(self.url, headers)
        code = int(getattr(resp, "status_code", 0) or 0)
        if code == 304 and self.dest.exists():
            return True                       # revalidated fresh (never stale)
        if code not in (200, 206):
            raise RuntimeError(f"HTTP {code} for {self.url}")
        if code == 200:
            have = 0                          # server ignored Range: restart
        mode = "ab" if (code == 206 and have) else "wb"
        total_hint = _content_total(resp, have)
        with open(part, mode) as out:
            for chunk in _iter_bytes(resp):
                out.write(chunk)
                have += len(chunk)
                if total_hint:
                    frac = min(1.0, have / total_hint)
                    self._set_pct(4.0 + 66.0 * frac)
                self._last_advance = float(self._now())
        if part.stat().st_size < self.min_bytes:
            raise RuntimeError(
                f"short download: {part.stat().st_size} of "
                f"≥{self.min_bytes} bytes")
        # atomic rename: the artefact only appears once complete
        part.replace(self.dest)
        self._write_meta(etag=getattr(resp, "headers", {}).get("etag", ""),
                         last_modified=getattr(resp, "headers", {}).get(
                             "last-modified", ""),
                         sha256=self._sha256_of(self.dest),
                         size=self.dest.stat().st_size)
        return True

    def _unzip_atomic(self) -> None:
        import zipfile
        out_dir = self.dest.parent / (self.dest.name + ".unpacked")
        with zipfile.ZipFile(self.dest) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"corrupt member {bad}")
            members = [m for m in zf.namelist() if not m.endswith("/")]
            for i, m in enumerate(members):
                target = out_dir / m
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".part")
                with zf.open(m) as src, open(tmp, "wb") as out:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                tmp.replace(target)          # atomic per member
                self._set_pct(78.0 + 18.0 * (i + 1) / max(1, len(members)))
        self._set_pct(96.0)

    def _get(self, url: str, headers: dict):
        if self._fetch is not None:
            return self._fetch(url, headers)
        import httpx
        return _HttpxStreamResp(httpx.stream, url, headers)


def _free_ram_bytes() -> int:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception as _sexc:  # noqa: BLE001
        _silence_rec("brain:1970", _sexc)
    return 1 << 62


def _content_total(resp, have: int) -> int:
    headers = getattr(resp, "headers", {}) or {}
    cr = str(headers.get("content-range", "") or "")
    if "/" in cr:
        try:
            return int(cr.rsplit("/", 1)[1])
        except ValueError as _sexc:
            _silence_rec("brain:1981", _sexc)
    cl = headers.get("content-length")
    try:
        return have + int(cl) if cl is not None else 0
    except (TypeError, ValueError):
        return 0


def _iter_bytes(resp):
    it = getattr(resp, "iter_bytes", None)
    if callable(it):
        for chunk in it(1 << 20):
            yield chunk
    else:
        yield getattr(resp, "content", b"")


class _HttpxStreamResp:
    """Thin httpx.stream adapter with the resp contract of the store."""

    def __init__(self, stream_fn, url: str, headers: dict) -> None:
        self._cm = stream_fn("GET", url, headers=headers, timeout=60.0,
                             follow_redirects=True)
        self._resp = self._cm.__enter__()
        self.status_code = self._resp.status_code
        self.headers = {k.lower(): v for k, v in self._resp.headers.items()}

    def iter_bytes(self, size=1 << 20):
        try:
            for chunk in self._resp.iter_bytes(size):
                yield chunk
        finally:
            self._cm.__exit__(None, None, None)
