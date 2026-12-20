"""Phase 4 — DB BRAIN truth: non-empty class labels, unique matrix labels,
honest synapse fields, ALPN reach, and the real flywire_783 census."""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from app.flywire import (SYNAPSE_NOT_STORED, UNLABELED, _alpn_reach,
                         _canonical_class_names)

REAL = Path(__file__).resolve().parents[1] / "assets/connectome/flywire_783.npz.gz"


def test_blank_and_whitespace_labels_become_unlabeled_and_unique():
    raw = np.array(["", "  ", "ME>LO", "ME>LO ", "CX"], dtype=object)
    names = _canonical_class_names(raw)
    assert names[0] == UNLABELED and names[1] == UNLABELED
    assert names[2] == "ME>LO" and names[3] == "ME>LO"   # same class after strip
    assert "" not in names and all(n.strip() == n for n in names)


def test_alpn_reach_counts_only_targets_of_alpn_rows():
    # neurons 0..3; ALPN = {0}; 0 -> 2 and 0 -> 3
    rows = [0, 0, 1, 2]
    cols = [2, 3, 0, 1]
    W = sparse.csr_matrix((np.ones(4, dtype=np.float32), (rows, cols)), shape=(4, 4))
    cls_code = np.array([0, 0, 1, 1], dtype=np.int32)   # class0={0,1}, class1={2,3}
    out = _alpn_reach(W, np.array([0]), cls_code, ["A", "B"])
    assert out["B"] == {"n": 2, "reached": 2, "pct": 100.0}
    assert out["A"] == {"n": 2, "reached": 0, "pct": 0.0}


def test_synapse_basis_constant_is_the_honest_label():
    assert SYNAPSE_NOT_STORED == "synapse census not stored in v1 file"


@pytest.mark.skipif(not REAL.exists(), reason="bundled connectome absent")
def test_real_flywire_census_labels_and_reach():
    with gzip.open(REAL, "rb") as fh:
        z = np.load(io.BytesIO(fh.read()), allow_pickle=True)
    cls = z["cls"]
    raw = sorted(set(cls.tolist()))
    names = _canonical_class_names(raw)
    assert "" not in names                       # 0 blank headers
    assert len(set(names)) == len(names)         # 0 duplicate labels
    blank = int((cls == "").sum())
    assert blank == 31736                        # not dropped: relabelled
    assert "unlabeled" in names
    # measured reach: Kenyon_Cell is reached, CX is sparse
    W = sparse.csr_matrix((z["W_data"], z["W_indices"], z["W_indptr"]),
                          shape=tuple(z["W_shape"]))
    code = np.searchsorted(np.array(raw, dtype=object), cls.astype(object)).astype(np.int32)
    reach = _alpn_reach(W, z["alpn_glob"], code, names)
    assert reach["Kenyon_Cell"]["n"] == 5177
    assert 35.0 < reach["Kenyon_Cell"]["pct"] < 36.0
    assert reach["CX"]["n"] == 2875 and reach["CX"]["pct"] < 2.0
    assert reach["ME>LO"]["pct"] == 0.0
    # no synapse-count claim: the stored data never reaches 5 per edge
    assert int((z["W_data"] >= 5).sum()) == 0
