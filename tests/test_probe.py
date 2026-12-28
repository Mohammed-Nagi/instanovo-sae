"""Toy-input tests for V1-8 representational probing (src/probe.py) and the two
annotator flags it uses. The real-checkpoint test is skipped without the file."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from pyteomics import mass
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import annotate
import probe
from schema import (
    ANNOTATION_SCHEMA_VERSION,
    EXTRACT_SCHEMA_VERSION,
    PROBE_LABELS_SCHEMA_VERSION,
    PROBE_RESULTS_SCHEMA_VERSION,
    SAE_SCHEMA_VERSION,
)
from train import SparseAutoencoder

REPO = Path(__file__).resolve().parents[1]
CHECKPOINT = REPO / "checkpoints" / "instanovo_v1.1.0.ckpt"


def ion_mz(seq: str, series: str, k: int, z: int, aa_mass=None) -> float:
    frag = seq[:k] if series == "b" else seq[-k:]
    return mass.fast_mass(frag, ion_type=series, charge=z, aa_mass=aa_mass or mass.std_aa_mass)


def shift(mz: float, ppm: float) -> float:
    """An observed m/z `ppm` away from the theoretical value (spectrum_utils' definition)."""
    return mz * (1 + ppm * 1e-6)


def cand(series, k, z=1):
    return {"ion_type": series, "ion_index": k, "charge": z, "neutral_loss": "", "isotope": 0, "mz_delta": 0.0}


STEPS = probe.residue_steps({a: m for a, m in mass.std_aa_mass.items() if len(a) == 1 and a.isupper()}
                            | {"M[UNIMOD:35]": 147.0354, "[UNIMOD:1]": 42.010565})


# --- annotator flags -------------------------------------------------------------------------

def _annotate(seq, mzs, z, **kw):
    order = np.argsort(mzs)
    mz = torch.tensor(np.asarray(mzs)[order], dtype=torch.float64)
    cands = annotate.run_spectrum_utils(seq, mz, torch.ones(len(mz)), 500.0, z, "by", 20.0, "ppm", False,
                                        strict=True, return_candidates=True, **kw)
    return [cands[int(np.flatnonzero(order == i)[0])] for i in range(len(mzs))]


def test_run_spectrum_utils_charge_and_loss_flags():
    seq = "PEPTIDEK"
    y5_2 = ion_mz(seq, "y", 5, 2)
    y4_h2o = ion_mz(seq, "y", 4, 1) - 18.010565
    default = _annotate(seq, [y5_2, y4_h2o], 2)
    assert default[0] == []                                          # z = 2: default cap is 1
    assert any(c["neutral_loss"] == "H2O" for c in default[1])       # pipeline losses on
    flagged = _annotate(seq, [y5_2, y4_h2o], 2, max_ion_charge=2, neutral_losses=False)
    assert [(c["ion_type"], c["ion_index"], c["charge"]) for c in flagged[0]] == [("y", 5, 2)]
    assert flagged[1] == []                                          # losses off


def test_by_candidates_tolerance_edges():
    seq = "PEPTIDEKAR"
    z = 3
    mzs = [shift(ion_mz(seq, "b", 2, 1), 5), shift(ion_mz(seq, "b", 3, 1), 15),
           shift(ion_mz(seq, "b", 4, 1), 25), shift(ion_mz(seq, "y", 5, 2), -9.9)]
    mzs_sorted = sorted(mzs)
    t = torch.tensor(mzs_sorted, dtype=torch.float32).double()
    for tol, expect in ((20.0, {"b2", "b3", "y5"}), (10.0, {"b2", "y5"})):
        cands = probe.by_candidates(seq, t, torch.ones(4), 400.0, z, tol)
        got = {f"{c['ion_type']}{c['ion_index']}" for cs in cands for c in cs}
        assert got == expect, tol


# --- per-peak attributes and the ladder -----------------------------------------------------------

def test_by_peak_attributes_populations_and_exclusions():
    L = 8
    cands = [[cand("b", 2)], [cand("y", 1)], [cand("b", 7)], [cand("b", 3), cand("y", 4)],
             [cand("y", 5, 2)], [], [cand("y", 3), cand("y", 6, 2)]]
    mz = [200.0, 147.1, 900.0, 400.0, 350.0, 600.0, 420.0]
    recs, _ = probe.by_peak_attributes(cands, mz, L, 3, STEPS, 20.0)
    E = probe.EXCLUDED
    assert [r["is_by"] for r in recs] == [1, E, E, 1, 1, 0, 1]          # y1 and b7 = b_{L-1} determined
    assert recs[1]["is_by_reason"] == recs[2]["is_by_reason"] == "determined"
    assert recs[3]["series"] == E and recs[3]["series_reason"] == "ambiguous"   # b/y coincidence
    assert recs[3]["index"] == E and recs[3]["is_by"] == 1
    assert recs[0]["series"] == 0 and recs[4]["series"] == 1 and recs[4]["charge"] == 1
    assert recs[6]["series"] == 1 and recs[6]["charge"] == E and recs[6]["charge_reason"] == "ambiguous"
    assert recs[5]["series"] == E and recs[5]["series_reason"] == "not_by"
    recs2, _ = probe.by_peak_attributes(cands, mz, L, 2, STEPS, 20.0)
    assert recs2[0]["charge"] == E and recs2[0]["charge_reason"] == "z<3"


def test_ladder_members_mass_step_adjacency_charge_and_tolerance():
    G, N, M_ox = 57.021464, 114.042927, 147.0354
    mz = np.array([300.0, 300.0 + G, 300.0 + N, 500.0, 500.0 + M_ox, 700.0, 700.0 + G / 2])
    cands = [[cand("b", 2)], [cand("b", 3)], [cand("b", 4)], [cand("y", 3)], [cand("y", 4)],
             [cand("y", 6, 1)], [cand("y", 7, 2)]]
    lad, n_nonadj = probe.ladder_members(cands, mz, STEPS, 20.0)
    assert lad[0][0] == (True, True)            # b2 - b3 one G apart, adjacent
    assert lad[2][0][0] is True                 # b4 - b2 = GG = N by mass: a ladder member by mass
    assert n_nonadj >= 1                        # ... and counted as a non-adjacent mass pair
    assert lad[3][0] == (True, True) and lad[4][0][0] is True   # M+16 step from the residue table
    assert lad[5][0] == (False, False) and lad[6][0] == (False, False)   # different charges: no partners
    # tolerance: the window is tol * 1e-6 * (mz_a + mz_b)
    w = 20e-6 * (300.0 + 300.0 + G)
    inside = probe.ladder_members([[cand("b", 2)], [cand("b", 3)]], [300.0, 300.0 + G + 0.99 * w], STEPS, 20.0)[0]
    outside = probe.ladder_members([[cand("b", 2)], [cand("b", 3)]], [300.0, 300.0 + G + 1.01 * w], STEPS, 20.0)[0]
    assert inside[0][0][0] is True and outside[0][0][0] is False


def test_residue_steps_drop_nterm_tags_and_dedupe():
    steps = probe.residue_steps({"L": 113.084064, "I": 113.084064, "[UNIMOD:1]": 42.010565,
                                 "M[UNIMOD:35]": 147.0354})
    assert steps.tolist() == [113.084064, 147.0354]


# --- pyteomics cross-check --------------------------------------------------------------------------

def test_pyteomics_crosscheck_agrees_and_catches_a_wrong_mass():
    pep = "ACDMNPEK"
    mods = [{"position": 2, "mod_name": "+57.02"}, {"position": 4, "mod_name": "+15.99"},
            {"position": 5, "mod_name": "+0.98"}]
    prof = "AC[+57.02]DM[+15.99]N[+0.98]PEK"
    frags = probe.pyteomics_fragments(pep, mods, 2)
    rng = np.random.default_rng(0)
    pick = [frags[i][3] for i in rng.choice(len(frags), 8, replace=False)]
    mz = np.sort(np.r_[[shift(m, p) for m, p in zip(pick, rng.uniform(-15, 15, 8))], [333.3, 777.7]])
    cands = probe.by_candidates(prof, torch.tensor(mz), torch.ones(len(mz)), 500.0, 3, 20.0)
    pm, ppm_of = probe.pyteomics_by_matches(mz, frags, 20.0)
    res = probe.compare_matches(cands, pm, ppm_of, 20.0)
    assert res["fatal"] == [] and res["n_agree"] == res["n_sus"] == res["n_pyteomics"] >= 8
    wrong = probe.pyteomics_fragments(pep, mods, 2, formulas=dict(probe.CROSSCHECK_MOD_FORMULAS, **{"+15.99": "O2"}))
    pm2, ppm2 = probe.pyteomics_by_matches(mz, wrong, 20.0)
    assert probe.compare_matches(cands, pm2, ppm2, 20.0)["fatal"]


def test_bare_sequence_strips_inline_mods_and_checks_proforma():
    assert probe.bare_sequence("IIGDAAKN(+.98)QAAINPR", "IIGDAAKN[+0.98]QAAINPR") == "IIGDAAKNQAAINPR"
    assert probe.bare_sequence("AC(+57.02)C(+57.02)SR", "AC[+57.02]C[+57.02]SR") == "ACCSR"
    assert probe.bare_sequence("PEPTIDEK", "PEPTIDEK") == "PEPTIDEK"
    with pytest.raises(ValueError):
        probe.bare_sequence("PEPTIDEK", "PEPTIDER")
    with pytest.raises(ValueError):
        probe.bare_sequence("PEN(ox)K", "PEN[+15.99]K")


def test_compare_matches_boundary_is_not_fatal():
    cands = [[cand("b", 2)]]
    res = probe.compare_matches(cands, set(), {(0, "b", 2, 1): 20.004}, 20.0)
    assert res["fatal"] == [] and len(res["boundary"]) == 1


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="no checkpoint at the default path")
def test_residue_mass_table_real_checkpoint():
    import instanovo_io
    table = instanovo_io.residue_mass_table(CHECKPOINT)
    assert len(table) == 30 and table["L"] == pytest.approx(113.084064)
    deltas = {d["token"]: d["delta"] for d in probe.residue_mass_deltas(table)}
    # InstaNovo's phospho residues use a 79.966000 delta (pyteomics HPO3: 79.966331), 3.3e-4 Da low;
    # every other residue agrees to 1e-5 (InstaNovo stores 5-6 decimals).
    phospho = {t for t in deltas if "UNIMOD:21" in t}
    assert phospho == {"S[UNIMOD:21]", "T[UNIMOD:21]", "Y[UNIMOD:21]"}
    assert all(-3.5e-4 < deltas[t] < -3.2e-4 for t in phospho)
    assert max(abs(v) for t, v in deltas.items() if t not in phospho) < 1e-5


# --- selection statistics ---------------------------------------------------------------------------

def _sparse_toy(seed=0, n=300, F=25):
    rng = np.random.default_rng(seed)
    dense = np.where(rng.random((n, F)) < 0.3, rng.integers(-3, 6, (n, F)) * 0.5, 0.0)   # ties and negatives
    dense[:, 0] = 0.0                                                                     # constant column
    return dense, rng


def test_sparse_feature_auroc_and_spearman_equal_dense():
    dense, rng = _sparse_toy()
    y = rng.random(len(dense)) < 0.4
    t = rng.integers(1, 12, len(dense))
    A = sp.csr_matrix(dense)
    auc = probe.sparse_feature_auroc(A, y)
    rho = probe.sparse_feature_spearman(A, t)
    for f in range(dense.shape[1]):
        assert auc[f] == pytest.approx(roc_auc_score(y, dense[:, f]), abs=1e-12)
        ref = spearmanr(dense[:, f], t).statistic if np.ptp(dense[:, f]) else 0.0
        assert rho[f] == pytest.approx(ref, abs=1e-10)


def test_code_feature_stats_equal_dense_on_bf16():
    rng = np.random.default_rng(1)
    x = torch.tensor(rng.normal(size=(400, 10)) * 3, dtype=torch.float32).to(torch.bfloat16)
    x[:, 3] = 0.0
    x[:5, 4] = -0.0
    bits = x.view(torch.int16).numpy().view(np.uint16)
    vals = probe.bf16_bits_to_f32(bits)
    assert np.array_equal(vals, x.float().numpy())
    keys = probe.bf16_order_keys(bits)
    order = np.argsort(vals[:, 0], kind="stable")
    assert np.all(np.diff(keys[order, 0].astype(int)) >= 0)
    rows = np.sort(rng.choice(400, 250, replace=False))
    y = rng.random(250) < 0.3
    t = rng.integers(1, 9, 250)
    auc = probe.code_feature_auroc(bits, y, rows=rows, block=4)
    rho = probe.code_feature_spearman(bits, t, rows=rows, block=3)
    for f in range(10):
        col = vals[rows, f]
        assert auc[f] == pytest.approx(roc_auc_score(y, col), abs=1e-12)
        ref = spearmanr(col, t).statistic if np.ptp(col) else 0.0
        assert rho[f] == pytest.approx(ref, abs=1e-10)


def test_select_top_ties_by_index_and_direction():
    score, direction = probe.selection_scores("binary", np.array([0.5, 0.25, 0.75, 0.75, 0.375]))
    assert probe.select_top(score, 3).tolist() == [1, 2, 3]
    assert direction.tolist() == [1.0, -1.0, 1.0, 1.0, -1.0]


# --- folds, shuffles, leakage -------------------------------------------------------------------------

def test_shuffle_within_groups_keeps_multisets_and_is_deterministic():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 20, 500)
    y = rng.integers(0, 3, 500)
    a = probe.shuffle_within_groups(y, groups, np.random.default_rng([1, 0]))
    b = probe.shuffle_within_groups(y, groups, np.random.default_rng([1, 0]))
    assert np.array_equal(a, b) and not np.array_equal(a, y)
    for g in range(20):
        assert sorted(a[groups == g]) == sorted(y[groups == g])


def test_make_folds_keep_groups_whole():
    rng = np.random.default_rng(0)
    groups = np.array([f"pep{i}" for i in rng.integers(0, 40, 600)])
    y = rng.integers(0, 2, 600)
    folds = probe.make_folds(y, groups)
    assert len(folds) == 5
    seen = {}
    for i, (tr, te) in enumerate(folds):
        assert not set(groups[tr]) & set(groups[te])
        for g in set(groups[te]):
            assert seen.setdefault(g, i) == i


def test_selection_uses_training_folds_only():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    train, test = np.arange(300), np.arange(300, 400)
    dense = np.zeros((n, 3))
    dense[300:, 0] = y[300:] * 5.0 + 1.0                 # perfect, but only in the test fold
    dense[:300, 0] = rng.random(300)
    dense[:, 1] = y * 1.0 + rng.random(n) * 1.5         # informative everywhere, weaker
    dense[:, 2] = rng.random(n)
    mats = probe.LayerMatrices(np.zeros((n, 2), np.uint16), sp.csr_matrix(dense))
    _scores, sel = probe.run_fold("binary", mats, None, np.arange(n), y, train, test, probes=("sae_1",))
    assert sel["sae"][0][0] == 1


# --- bootstrap ---------------------------------------------------------------------------------------

def test_weighted_metrics_equal_explicit_resampling():
    rng = np.random.default_rng(0)
    n = 60
    score = rng.integers(0, 8, n).astype(float)         # ties
    y = rng.integers(0, 2, n)
    t = rng.integers(1, 6, n)
    W = rng.integers(0, 3, (7, n))
    auc = probe.weighted_auroc(score, y, W)
    rho = probe.weighted_spearman(score, t, W)
    for b in range(7):
        idx = np.repeat(np.arange(n), W[b])
        assert auc[b] == pytest.approx(roc_auc_score(y[idx], score[idx]), abs=1e-12)
        assert rho[b] == pytest.approx(spearmanr(score[idx], t[idx]).statistic, abs=1e-10)


def test_fold_multiplicities_deterministic_and_complete():
    m1 = probe.fold_multiplicities([np.arange(5), np.arange(8)], n_boot=20)
    m2 = probe.fold_multiplicities([np.arange(5), np.arange(8)], n_boot=20)
    assert all(np.array_equal(a, b) for a, b in zip(m1, m2))
    assert m1[0].shape == (20, 5) and np.all(m1[0].sum(1) == 5) and np.all(m1[1].sum(1) == 8)


def test_recovered_fraction():
    assert probe.recovered_fraction("binary", 0.8, 0.9) == pytest.approx(0.75)
    assert probe.recovered_fraction("ordinal", 0.4, 0.8) == pytest.approx(0.5)


# --- legibility ----------------------------------------------------------------------------------------

def test_legibility_categories():
    assert probe.legibility(False, -1, 0, 0.02) == "not decodable"
    assert probe.legibility(True, -0.01, 0.02, 0.02) == "legible"
    assert probe.legibility(True, -0.05, -0.01, 0.02) == "legible"         # SAE beats raw
    assert probe.legibility(True, 0.021, 0.05, 0.02) == "not legible"
    assert probe.legibility(True, 0.0, 0.03, 0.02) == "undetermined"
    assert probe.headline("legible", "legible") == "single-feature legible"
    assert probe.headline("not legible", "legible") == "legible with 16 features"
    assert probe.headline("not legible", "undetermined") == "undetermined"


def test_probe_sample_rule():
    n = {c: 1024 for c in probe.PROBE_CHUNKS}
    a = probe.probe_sample(n)
    assert a == probe.probe_sample(n) and len(a) == 2400
    assert 1 not in {c for c, _ in a}
    for c in probe.PROBE_CHUNKS:
        s = [x for cc, x in a if cc == c]
        assert len(s) == 200 and s == sorted(set(s))
    with pytest.raises(ValueError):
        probe.probe_sample({**n, 0: 10})


# --- encoding -----------------------------------------------------------------------------------------

def _toy_sae(d_model=8, d_dict=12, seed=0):
    torch.manual_seed(seed)
    sae = SparseAutoencoder(d_model, d_dict, k=3, k_aux=0)
    sae.b_enc.data = torch.randn(d_dict) * 0.3
    sae.jumprelu_threshold = torch.tensor(0.2)
    sae.eval()
    return sae


@pytest.mark.parametrize("batch", [1, 3, 64])
def test_encode_rows_equals_dense_forward(batch):
    sae = _toy_sae()
    acts = (torch.randn(40, 8) + 0.3).to(torch.bfloat16)
    rows = np.array([3, 4, 5, 10, 11, 30, 39])
    bits, feats = probe.encode_rows(sae, acts, rows, batch=batch)
    dense = sae.forward_inference(acts[torch.as_tensor(rows)].float())["features"].numpy()
    np.testing.assert_allclose(feats.toarray(), dense, rtol=1e-5, atol=1e-6)   # BLAS: ulp-level by batch size
    assert feats.nnz == int((dense != 0).sum())
    assert np.array_equal(probe.bf16_bits_to_f32(bits), acts[torch.as_tensor(rows)].float().numpy())


# --- end to end on a toy tree --------------------------------------------------------------------------

AAS = "ACDEFGHKLMNPQRSTVWY"


def _toy_tree(root: Path, n_per_chunk=8, chunks=(0, 52), d_model=8):
    rng = np.random.default_rng(3)
    (root / "extract" / "chunks").mkdir(parents=True)
    (root / "annotation" / "labels").mkdir(parents=True)
    for ci in chunks:
        peps, mzs, ints, pmzs, t2s, pos = [], [], [], [], [], []
        for s in range(n_per_chunk):
            pep = "".join(rng.choice(list(AAS), 11)) + "K"
            ions = [("b", 2, 1), ("b", 3, 1), ("b", 4, 1), ("y", 3, 1), ("y", 4, 1), ("y", 5, 1),
                    ("b", 7, 1), ("y", 8, 1), ("y", 6, 2), ("b", 5, 2)]
            peaks = [shift(ion_mz(pep, a, k, z), rng.uniform(-5, 5)) for a, k, z in ions]
            peaks += list(rng.uniform(150, 1400, 10))
            peaks = np.sort(np.array(peaks))
            peps.append(pep)
            mzs.append(torch.tensor(peaks, dtype=torch.float32))
            ints.append(torch.tensor(rng.uniform(1, 100, len(peaks)), dtype=torch.float32))
            pmzs.append((mass.fast_mass(pep) + 3 * 1.007276) / 3)
            t2s += [s] * (len(peaks) + 1)
            pos += list(range(len(peaks) + 1))
        n_tok = len(t2s)
        acts = torch.randn(n_tok, d_model).to(torch.bfloat16)
        torch.save({"total_tokens": n_tok, "n_spectra": n_per_chunk, "token_to_spectrum": torch.tensor(t2s),
                    "token_to_position": torch.tensor(pos), "spectrum_ids": [str(1000 * ci + s) for s in range(n_per_chunk)],
                    "peptides": peps, "proforma_strings": peps, "modifications": [[] for _ in peps],
                    "precursor_charges": torch.full((n_per_chunk,), 3), "precursor_mzs": torch.tensor(pmzs),
                    "mz_arrays": mzs, "intensity_arrays": ints}, root / "extract" / "chunks" / f"meta_{ci:05d}.pt")
        for L in probe.LAYERS:
            torch.save({"activations": acts}, root / "extract" / "chunks" / f"acts_L{L}_{ci:05d}.pt")
        peak_mzs = torch.zeros(n_tok)
        for s in range(n_per_chunk):
            r = [i for i in range(n_tok) if t2s[i] == s and pos[i] >= 1]
            peak_mzs[r] = mzs[s]
        z = torch.zeros(n_tok, dtype=torch.long)
        torch.save({"total_tokens": n_tok, "token_labels": torch.zeros(n_tok, 2, dtype=torch.bool),
                    "ion_type_ids": z, "ion_indices": z, "fragment_charges": z, "neutral_loss_ids": z,
                    "peak_mzs": peak_mzs}, root / "annotation" / "labels" / f"chunk_{ci:05d}.pt")
    (root / "extract" / "manifest.json").write_text(json.dumps({
        "schema_version": EXTRACT_SCHEMA_VERSION, "n_chunks": len(chunks),
        "chunks": [{"idx": ci, "meta": f"chunks/meta_{ci:05d}.pt",
                    "activations": {str(L): f"chunks/acts_L{L}_{ci:05d}.pt" for L in probe.LAYERS}}
                   for ci in chunks]}))
    (root / "annotation" / "annotation_manifest.json").write_text(json.dumps({
        "schema_version": ANNOTATION_SCHEMA_VERSION, "n_chunks": 60,
        "chunks": [{"idx": i, "path": f"labels/chunk_{i:05d}.pt"} for i in range(60)],
        "registry": {"names": ["a", "b"], "diagnostic": [], "family_of": {}}, "base_rates": {}}))
    ckpt = root / "toy_instanovo.ckpt"
    torch.save({"config": {"residues": {a: float(mass.std_aa_mass[a]) for a in AAS + "I"}
                           | {"[UNIMOD:1]": 42.010565}}}, ckpt)
    sae = _toy_sae(d_model=d_model)
    (root / "sae" / "layer_2" / "seed_0").mkdir(parents=True)
    torch.save({"schema_version": SAE_SCHEMA_VERSION, "d_model": d_model, "d_dict": sae.d_dict, "k": 3,
                "k_aux": 0, "config": {}, "W_enc": sae.W_enc.data, "b_enc": sae.b_enc.data,
                "W_dec": sae.W_dec.data, "b_dec": sae.b_dec.data, "jumprelu_threshold": sae.jumprelu_threshold,
                "firing_count": sae.firing_count, "tokens_seen": 0},
               root / "sae" / "layer_2" / "seed_0" / "checkpoint.pt")
    return ckpt


def test_end_to_end_toy_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "N_BOOT", 40)
    monkeypatch.setattr(probe, "N_SHUFFLES", 2)
    ckpt = _toy_tree(tmp_path)
    summary = probe.build_labels(tmp_path, ckpt, log=lambda *_: None, crosscheck_n=4, n_decoys=3,
                                 per_chunk=6, chunks=(0, 52))
    od = probe.out_dir(tmp_path)
    assert summary["crosscheck_ok"] and summary["n_spectra"] == 12
    for name in ("sample.json", "labels_20ppm.parquet", "labels_10ppm.parquet", "crosscheck.json", "chance.csv",
                 "labels_summary.json"):
        assert (od / name).is_file(), name
    labels = probe.load_labels(tmp_path, 20.0)
    assert (labels["is_by"] == 1).sum() >= 12 * 8
    assert json.loads((od / "sample.json").read_text())["schema_version"] == PROBE_LABELS_SCHEMA_VERSION
    out = probe.run_probes(tmp_path, layers=(2,), log=lambda *_: None)
    assert out["schema_version"] == PROBE_RESULTS_SCHEMA_VERSION
    import csv
    res = list(csv.DictReader(open(od / "probe_results.csv")))
    assert len(res) == len(probe.ATTRIBUTES) * len(probe.CONFIGS) * len(probe.PROBES)
    leg = list(csv.DictReader(open(od / "legibility.csv")))
    assert len(leg) == len(probe.ATTRIBUTES) * len(probe.CONFIGS)
    assert {r["headline"] for r in leg} <= {"single-feature legible", "legible with 16 features", "not legible",
                                            "undetermined", "not decodable"}
    prim = [r for r in res if r["grouping"] == "spectrum" and r["tol_ppm"] == "20.0"]
    assert all(int(r["n_null"]) == 2 for r in prim)
    # Amendment 1 reading, from the saved units: R - I agrees with legibility.csv's paired CI
    outc = probe.write_outcomes(tmp_path, layers=(2,))
    assert len(outc) == len(leg) and (od / probe.OUTCOMES_FILE).is_file()
    by_key = {(r["attribute"], r["grouping"], float(r["tol_ppm"])): r for r in leg}
    for r in outc:
        lr = by_key[(r["attribute"], r["grouping"], r["tol_ppm"])]
        assert r["raw_minus_input_ci_low"] == pytest.approx(float(lr["raw_dense_minus_input_ci_low"]), abs=1e-12)
        assert r["raw_minus_input_ci_high"] == pytest.approx(float(lr["raw_dense_minus_input_ci_high"]), abs=1e-12)
        assert r["f_I_defined"] == (r["raw_vs_input"] == "greater")
        assert math.isnan(r["f_I_16"]) != r["f_I_defined"]
        assert r["outcome"] in {"a", "b", "a or b", "c", "undetermined", "not decodable"}
    # Amendment 2, from the saved fold scores; the pooled column repeats probe_results.csv
    wit = probe.write_within(tmp_path, layers=(2,))
    assert [(r["attribute"], r["pairs"]) for r in wit] == [
        ("ladder", "same_spectrum"), ("ladder", "same_spectrum_and_series"), ("series", "same_spectrum"),
        ("is_by", "same_spectrum"), ("charge", "same_spectrum")]
    est = {(r["attribute"], r["probe"]): float(r["estimate"]) for r in prim}
    for r in wit:
        assert r["raw_dense_pooled"] == pytest.approx(est[(r["attribute"], "raw_dense")])
        assert r["peak_level_claim"] == (r["raw_minus_input_ci_low"] > 0.02)
        assert math.isnan(r["f_I_16"]) != r["peak_level_claim"]
    assert wit[1]["n_pairs"] <= wit[0]["n_pairs"]
    # index fault checks: both checks, resumable, same folds (fold 0 of raw dense is refitted and compared)
    chk = probe.run_index_checks(tmp_path, layers=(2,), log=lambda *_: None)
    assert [r["check"] for r in chk] == list(probe.INDEX_CHECKS)
    assert all(r["raw_dense_refit_max_abs_diff"] < 1e-6 for r in chk)
    assert probe.run_index_checks(tmp_path, layers=(2,), log=lambda *_: None) == chk


def test_within_group_pairs_equal_brute_force():
    rng = np.random.default_rng(0)
    n, G = 400, 23
    g = rng.integers(0, G - 1, n)                       # the last group is empty
    y = rng.random(n) < 0.3 + 0.4 * (g % 2)
    y[g == 3], y[g == 4] = True, False                  # single-class groups give no pairs
    s = np.round(rng.normal(size=n) + 0.5 * y, 1)       # ties
    U, T = probe.within_group_pairs(s, y, g, G)
    for k in range(G):
        p, q = s[(g == k) & y], s[(g == k) & ~y]
        assert T[k] == len(p) * len(q)
        assert U[k] == pytest.approx(sum((a > b) + 0.5 * (a == b) for a in p for b in q))
        if T[k]:
            assert U[k] / T[k] == pytest.approx(roc_auc_score(y[g == k], s[g == k]))


def test_within_metric_ignores_spectrum_level_scores_and_weights_by_multiplicity():
    # a score that only separates spectra (high-rate spectra score higher) is at chance within spectra
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(40), 30)
    rate = np.where(np.arange(40) % 2, 0.9, 0.1)
    y = rng.random(len(g)) < rate[g]
    U, T = probe.within_group_pairs(rate[g], y, g, 40)
    assert roc_auc_score(y, rate[g]) > 0.8 and U.sum() / T.sum() == 0.5
    # adding a per-spectrum offset changes nothing within spectra
    s = rng.normal(size=len(g)) + y
    a, b = (probe.within_group_pairs(x, y, g, 40)[0] for x in (s, s + 100 * rate[g]))
    assert np.array_equal(a, b)
    # bootstrap: multiplicity m counts a spectrum's own pairs m times
    U, T = probe.within_group_pairs(s, y, g, 40)
    M = np.vstack([np.ones(40, int), rng.integers(0, 4, 40)])
    est, boot = probe.within_metric([U], [T], [M])
    assert boot[0] == pytest.approx(est)
    reps = np.repeat(np.arange(40), M[1])
    assert boot[1] == pytest.approx(U[reps].sum() / T[reps].sum())


def test_spectrum_codes_refuse_a_repeated_id():
    assert np.array_equal(probe._spectrum_codes(np.array([7, 7, 9]), np.array([0, 0, 1])), [0, 0, 1])
    with pytest.raises(RuntimeError):
        probe._spectrum_codes(np.array([7, 7, 7]), np.array([0, 0, 1]))


# --- Amendment 1: reading the results ---------------------------------------------------------------

def test_gain_recovered_raw_vs_input_and_outcome():
    assert probe.gain_recovered(0.85, 0.90, 0.80) == pytest.approx(0.5)
    assert probe.gain_recovered(0.75, 0.90, 0.80) == pytest.approx(-0.5)      # SAE below input-only
    assert probe.gain_recovered(0.30, 0.50, 0.10) == pytest.approx(0.5)       # rho, same form
    d = 0.02
    assert probe.raw_vs_input(0.021, 0.05, d) == "greater"
    assert probe.raw_vs_input(-0.05, -0.021, d) == "less"
    assert probe.raw_vs_input(-0.02, 0.02, d) == "equivalent"
    assert probe.raw_vs_input(0.01, 0.03, d) == "undetermined"                # > 0 but not above delta
    assert probe.outcome(False, "greater", 0.9, 1.0) == "not decodable"
    assert probe.outcome(True, "greater", 0.51, 0.9) == "a"
    assert probe.outcome(True, "greater", 0.1, 0.49) == "b"
    assert probe.outcome(True, "greater", 0.4, 0.6) == "a or b"
    assert probe.outcome(True, "equivalent", math.nan, math.nan) == "c"
    assert probe.outcome(True, "less", math.nan, math.nan) == "c"
    assert probe.outcome(True, "undetermined", math.nan, math.nan) == "undetermined"


def test_outcome_rows_f_I_only_where_raw_beats_input():
    rng = np.random.default_rng(0)
    cfg = probe.PRIMARY_CONFIG
    def cell(r, i, s16, s1):
        est = {"raw_dense": r, "input_only": i, "sae_16": s16, "sae_1": s1}
        rows = [{"attribute": "is_by", "layer": 2, "grouping": cfg[0], "tol_ppm": cfg[1], "probe": p,
                 "estimate": v, "ci_low": (0.6 if p == "raw_dense" else math.nan),
                 "null_max": (0.52 if p == "raw_dense" else math.nan)} for p, v in est.items()]
        noise = rng.normal(0, 0.002, 200)                  # shared resamples: paired differences are tight
        boots = {("is_by", 2) + cfg + (p,): v + noise for p, v in est.items()}
        return probe.outcome_rows(rows, boots, (2,), attributes=("is_by",), configs=(cfg,))[0]
    a = cell(0.90, 0.80, 0.88, 0.82)                       # f_I(16) = 0.8 -> a
    assert a["raw_vs_input"] == "greater" and a["f_I_defined"]
    assert a["f_I_16"] == pytest.approx(0.8) and a["f_I_1"] == pytest.approx(0.2) and a["outcome"] == "a"
    b = cell(0.90, 0.80, 0.79, 0.70)                       # SAE-16 below input-only -> b
    assert b["f_I_16"] < 0 and b["outcome"] == "b"
    c = cell(0.85, 0.845, 0.84, 0.80)                      # R - I within delta -> not defined, c
    assert c["raw_vs_input"] == "equivalent" and not c["f_I_defined"]
    assert math.isnan(c["f_I_16"]) and math.isnan(c["f_I_16_ci_low"]) and c["outcome"] == "c"


# --- resumability (implementation change, 2026-12-17) ----------------------------------------------

RUN_SCRIPT = r"""
import json, os, sys
sys.path.insert(0, sys.argv[3])
import probe
probe.N_BOOT, probe.N_SHUFFLES = 40, 2
root, kill_after = sys.argv[1], int(sys.argv[2])
if kill_after >= 0:
    save, n = probe.save_unit, [0]
    def killing(path, fp, arrays, meta):
        if n[0] == kill_after:          # die mid-write: a partial temp file, no rename, no cleanup
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_name(path.name + ".tmp").write_bytes(b"PK\x03\x04partial")
            os._exit(9)
        n[0] += 1
        save(path, fp, arrays, meta)
    probe.save_unit = killing
out = probe.run_probes(root, layers=(2,), log=lambda *a: None)
print(json.dumps(out["units"]))
"""


def _labelled_toy(root: Path, monkeypatch) -> None:
    ckpt = _toy_tree(root)
    probe.build_labels(root, ckpt, log=lambda *_: None, crosscheck_n=4, n_decoys=3, per_chunk=6, chunks=(0, 52))


def _run(script: Path, root: Path, kill_after: int):
    import subprocess
    import sys
    return subprocess.run([sys.executable, str(script), str(root), str(kill_after), str(REPO / "src")],
                          capture_output=True, text=True, timeout=600)


def test_killed_and_resumed_run_equals_uninterrupted(tmp_path, monkeypatch):
    import shutil
    a, b = tmp_path / "a", tmp_path / "b"
    _labelled_toy(a, monkeypatch)
    shutil.copytree(a, b)
    script = tmp_path / "run.py"
    script.write_text(RUN_SCRIPT)

    full = _run(script, a, -1)
    assert full.returncode == 0, full.stderr
    assert json.loads(full.stdout.strip().splitlines()[-1])["loaded"] == 0

    killed = _run(script, b, 150)                 # inside the layer-2 units
    assert killed.returncode == 9, killed.stderr
    ud = probe.out_dir(b) / probe.UNITS_SUBDIR
    assert len(list(ud.glob("*.npz"))) == 150 and len(list(ud.glob("*.tmp"))) == 1
    assert not (probe.out_dir(b) / "probe_results.csv").exists()

    resumed = _run(script, b, -1)
    assert resumed.returncode == 0, resumed.stderr
    units = json.loads(resumed.stdout.strip().splitlines()[-1])
    # finished units are reused (fold units under a finished aggregate are not even read)
    assert units["loaded"] > 0 and units["computed"] > 0
    names = lambda o: sorted(f.name for f in (o / probe.UNITS_SUBDIR).iterdir())   # noqa: E731
    assert names(probe.out_dir(a)) == names(probe.out_dir(b))          # no stray temp file left

    oa, ob = probe.out_dir(a), probe.out_dir(b)
    for name in ("probe_results.csv", "legibility.csv", "selected_features.csv"):
        assert (oa / name).read_bytes() == (ob / name).read_bytes(), name
    sa, sb = (json.loads((o / "summary.json").read_text()) for o in (oa, ob))
    for s_ in (sa, sb):
        for k in ("timings_s", "units", "memory"):
            s_.pop(k, None)
    assert sa == sb
    # every unit file is identical too (same inputs, same seeds, same order of operations)
    for f in sorted((oa / probe.UNITS_SUBDIR).glob("*.npz")):
        with np.load(f) as za, np.load(ob / probe.UNITS_SUBDIR / f.name) as zb:
            assert za.files == zb.files
            for k in za.files:
                assert np.array_equal(za[k], zb[k]), (f.name, k)

    again = _run(script, b, -1)                   # a finished run recomputes nothing
    assert json.loads(again.stdout.strip().splitlines()[-1])["computed"] == 0


def test_units_from_other_inputs_or_settings_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "N_BOOT", 40)
    monkeypatch.setattr(probe, "N_SHUFFLES", 2)
    _labelled_toy(tmp_path, monkeypatch)
    probe.run_probes(tmp_path, layers=(2,), log=lambda *_: None)
    with monkeypatch.context() as m:
        m.setattr(probe, "LOGREG_C", 0.5)
        with pytest.raises(RuntimeError, match="other inputs or settings"):
            probe.run_probes(tmp_path, layers=(2,), log=lambda *_: None)
    sample = probe.out_dir(tmp_path) / "sample.json"
    sample.write_text(sample.read_text() + " ")
    with pytest.raises(RuntimeError, match="other inputs or settings"):
        probe.run_probes(tmp_path, layers=(2,), log=lambda *_: None)


def test_unit_round_trip_and_unreadable_unit(tmp_path):
    p = tmp_path / "u" / "x.npz"
    arrays = {"s": np.array([0.1, np.nan, 3.0]), "i": np.arange(4)}
    meta = {"rows": [{"v": np.float64(0.30000000000000004), "ok": np.bool_(True), "n": np.int32(7)}],
            "nan": float("nan")}
    probe.save_unit(p, "fp1", arrays, meta)
    got, gm = probe.load_unit(p, "fp1")
    assert np.array_equal(got["s"], arrays["s"], equal_nan=True) and np.array_equal(got["i"], arrays["i"])
    assert gm["rows"] == [{"v": 0.30000000000000004, "ok": True, "n": 7}] and np.isnan(gm["nan"])
    assert probe.load_unit(tmp_path / "u" / "missing.npz", "fp1") is None
    with pytest.raises(RuntimeError, match="other inputs"):
        probe.load_unit(p, "fp2")
    p.write_bytes(b"PK\x03\x04partial")
    with pytest.raises(RuntimeError, match="unreadable"):
        probe.load_unit(p, "fp1")


def test_summary_records_code_and_pilot_writes_where_told(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "N_BOOT", 40)
    monkeypatch.setattr(probe, "N_SHUFFLES", 2)
    _labelled_toy(tmp_path, monkeypatch)
    out = probe.run_probes(tmp_path, layers=(2,), log=lambda *_: None)
    code = out["code"]
    assert len(code["start"]["commit"]) == 40 and code["changed_during_run"] is False
    assert code["start"]["probe_py_sha256_16"] == probe.sha256_16(Path(probe.__file__))
    assert json.loads((probe.out_dir(tmp_path) / "summary.json").read_text())["code"] == code
    target = tmp_path / "analysis" / "v1_8" / "pilot_rerun" / "pilot.json"
    pil = probe.run_probes(tmp_path, layers=(2,), log=lambda *_: None, pilot=True, pilot_out=target)
    assert target.is_file() and not (probe.out_dir(tmp_path) / "pilot.json").exists()
    assert json.loads(target.read_text())["fold0_metrics"] == pil["fold0_metrics"]
    assert pil["code"]["commit"] == code["start"]["commit"]
