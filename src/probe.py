"""probe.py — V1-8 representational probing (pre-registered in RECORD.md, V1-8).

Do the SAEs represent b/y fragment structure legibly: do a few SAE features
decode an attribute almost as well as the full raw encoder activation?

Two stages and three follow-ups on the finished run, through `python -m analysis`:
  --probe-labels  b/y-only ground truth per peak token at 20 and 10 ppm
                  (spectrum_utils, losses off, explicit max_ion_charge), the
                  ladder, an independent pyteomics cross-check, decoy chance
                  rates and contamination counts -> analysis/v1_8/
  --probe         probes per attribute and layer (SAE-1, SAE-16, raw dense,
                  raw-1, raw-16, input-only), grouped folds, a within-spectrum
                  label-shuffle null, bootstrap CIs over spectra, and the
                  pre-registered "legible" categories -> analysis/v1_8/
                  (--pilot: layer 2, is_by, one fold of each probe, timed and
                  extrapolated; writes pilot.json only)
  --probe-outcomes      Amendment 1: raw vs input-only, f_I and the a/b/c outcome
                        per cell, from the saved units -> outcomes.csv
  --probe-within        Amendment 2: within-spectrum AUROC from the saved test
                        scores, no refits -> within_spectrum.csv
  --probe-index-checks  the Amendment 1 fault checks for index
                        -> index_fault_checks.csv

Every constant below is fixed by the pre-registration; changing one is a
deviation, logged in RECORD.md. The pipeline is read through evaluate.ChunkStream,
train.load_sae_from_checkpoint, annotate and instanovo_io only. Torch, sklearn,
pyteomics and pandas are imported inside the functions that need them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# --- Pre-registered settings (RECORD.md, V1-8) --------------------------------------

PROBE_CHUNKS = (0, 52, 104, 156, 208, 260, 312, 364, 416, 468, 520, 572)
PER_CHUNK = 200
SAMPLE_SEED = 0
TOLERANCES_PPM = (20.0, 10.0)
PRIMARY_TOL = 20.0
N_DECOYS = 20
N_BOOT = 2_000
BOOT_SEED = 0
CROSSCHECK_N = 300
CROSSCHECK_SEED = 1
BOUNDARY_PPM = 0.01
ATTRIBUTES = ("is_by", "series", "index", "charge", "ladder")
TASK = {"is_by": "binary", "series": "binary", "index": "ordinal", "charge": "binary", "ladder": "binary"}
CHANCE_INDEX_BINS = ((2, 4), (5, 8), (9, None))
STRAT_INDEX_EDGES = (5, 9)                   # bins 1-4 / 5-8 / >=9 for fold stratification
K_SPARSE = 16
N_FOLDS = 5
FOLD_SEED = 0
N_SHUFFLES = 10
SHUFFLE_SEED = 1
DELTA = {"binary": 0.02, "ordinal": 0.04}
LAYERS = (2, 4, 6, 8)
ENCODE_BATCH = 1024
LOGREG_C = 1.0
LOGREG_MAX_ITER = 2000
RIDGE_ALPHA = 1.0
CONFIGS = (("spectrum", 20.0), ("peptide", 20.0), ("spectrum", 10.0))   # primary first
PRIMARY_CONFIG = CONFIGS[0]
PROBES = ("sae_1", "sae_16", "raw_dense", "raw_1", "raw_16", "input_only")
INPUT_FEATURES = ("mz", "log_intensity", "intensity_rank", "rank_fraction", "precursor_mz",
                  "precursor_charge", "precursor_neutral_mass", "mz_over_neutral_mass")
CROSSCHECK_MOD_FORMULAS = {"+57.02": "H3C2NO", "+15.99": "O", "+0.98": "H-1N-1O1"}
UNIMOD_FORMULAS = {4: "H3C2NO", 35: "O", 7: "H-1N-1O1", 21: "HPO3"}
PROTON_MASS = 1.007276
EXCLUDED = -1                                # attribute value of a peak outside the population
OUT_SUBDIR = ("analysis", "v1_8")

CAVEATS = (
    "Every probed spectrum was SAE training data: none of the 12 chunks is an SAE validation chunk "
    "(Finding 7). One dataset (yeast, nine-species benchmark); generalisation to unseen spectra or "
    "other data is untested.",
    "Activations are the stored bf16 extraction.",
    "Legible means decodable by a probe, not used by the model: no causal claim.",
    "Labels are b/y only, losses off; b/y peaks with a loss or at 13C isotope 1 stay is_by negatives "
    "(counted in contamination).",
)


def out_dir(root: Path) -> Path:
    return Path(root).joinpath(*OUT_SUBDIR)


def max_ion_charge(precursor_charge: int) -> int:
    """The registered fragment-charge cap: min(2, max(1, z - 1))."""
    return min(2, max(1, int(precursor_charge) - 1))


def sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_csv_atomic(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    import csv
    import io
    columns = columns or (list(rows[0]) if rows else [])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in columns})
    _atomic_write_text(path, buf.getvalue())


# --- Sample ----------------------------------------------------------------------------

def probe_sample(n_spectra_by_chunk: dict[int, int], per_chunk: int | None = None,
                 seed: int | None = None, chunks=None) -> list[tuple[int, int]]:
    """The registered sample: per chunk, in chunk order, `per_chunk` spectra drawn
    without replacement by one np.random.default_rng(seed), sorted. (None =
    the registered constant, read at call time.)"""
    per_chunk = PER_CHUNK if per_chunk is None else per_chunk
    chunks = PROBE_CHUNKS if chunks is None else chunks
    rng = np.random.default_rng(SAMPLE_SEED if seed is None else seed)
    out = []
    for c in chunks:
        n = int(n_spectra_by_chunk[c])
        if n < per_chunk:
            raise ValueError(f"chunk {c} holds {n} spectra, fewer than {per_chunk}")
        out += [(int(c), int(s)) for s in sorted(rng.choice(n, per_chunk, replace=False).tolist())]
    return out


# --- Ground truth -------------------------------------------------------------------------

def residue_steps(table: dict[str, float]) -> np.ndarray:
    """Distinct residue masses of InstaNovo's table, modified residues included,
    N-terminal tags (tokens not starting with a letter) excluded."""
    return np.array(sorted({round(float(m), 6) for tok, m in table.items() if tok[:1].isalpha()}))


def by_candidates(proforma: str, mz, intensity, precursor_mz: float, precursor_charge: int, tol: float,
                  losses: bool = False, max_isotope: int = 0) -> list[list[dict]]:
    """All b/y candidates per peak (best first) under the registered settings:
    ion types "by", `tol` ppm, max_ion_charge min(2, max(1, z - 1)), losses off
    (losses=True / max_isotope=1 only for the contamination count)."""
    import torch
    import annotate
    nl = {k: v for k, v in annotate.NEUTRAL_LOSSES.items() if k is not None} if losses else False
    return annotate.run_spectrum_utils(
        proforma=proforma, mz_array=torch.as_tensor(mz), intensity_array=torch.as_tensor(intensity),
        precursor_mz=float(precursor_mz), precursor_charge=int(precursor_charge), ion_types="by",
        fragment_tol_mass=float(tol), fragment_tol_mode="ppm", enable_internal=False, strict=True,
        max_isotope=max_isotope, return_candidates=True,
        max_ion_charge=max_ion_charge(precursor_charge), neutral_losses=nl)


def ladder_members(cands: list[list[dict]], mz, steps: np.ndarray, tol: float) -> tuple[list[list[tuple]], int]:
    """Per peak, per candidate, (mass-step ladder, index-adjacent ladder).

    Mass step (the registered definition): another peak holding a candidate of
    the same series and charge z lies one residue mass away,
    |dmz - m_r / z| <= tol * 1e-6 * (mz_a + mz_b) for some r in `steps`.
    Index-adjacent (the check): another peak holding a candidate of the same
    series and charge at index k +/- 1, no mass condition. Also returns the
    number of unordered mass-step pairs whose indices are not adjacent."""
    mz = np.asarray(mz, dtype=np.float64)
    groups: dict[tuple, list[tuple[int, int, int]]] = defaultdict(list)    # (s, z) -> (peak, k, cand pos)
    for j, cs in enumerate(cands):
        for ci, c in enumerate(cs):
            groups[(c["ion_type"], int(c["charge"]))].append((j, int(c["ion_index"]), ci))
    out: list[list[tuple]] = [[None] * len(cs) for cs in cands]
    n_nonadjacent = 0
    for (_s, z), members in groups.items():
        js = np.array([m[0] for m in members])
        ks = np.array([m[1] for m in members])
        m = mz[js]
        other = js[:, None] != js[None, :]
        d = np.abs(m[:, None] - m[None, :])
        w = tol * 1e-6 * (m[:, None] + m[None, :])
        hit = (np.abs(d[..., None] - steps[None, None, :] / z) <= w[..., None]).any(-1) & other
        adj = (np.abs(ks[:, None] - ks[None, :]) == 1) & other
        n_nonadjacent += int(np.triu(hit & ~adj, 1).sum())
        for e, (j, _k, ci) in enumerate(members):
            out[j][ci] = (bool(hit[e].any()), bool(adj[e].any()))
    return out, n_nonadjacent


def _single(values: set):
    return next(iter(values)) if len(values) == 1 else None


def by_peak_attributes(cands: list[list[dict]], mz, peptide_length: int, precursor_charge: int,
                       steps: np.ndarray, tol: float) -> tuple[list[dict], dict]:
    """The registered per-peak attributes and populations from by_candidates.

    Value EXCLUDED (-1) = outside that attribute's population; the reason says
    why: not_by, determined (a candidate is y1 or b_{L-1}; dropped from every
    population), z<3 (charge only), ambiguous (the peak's candidates disagree on
    the attribute). is_by and charge are 1/0; series y = 1, b = 0; index = k."""
    import annotate
    ladder, n_nonadjacent = ladder_members(cands, mz, steps, tol)
    recs = []
    for j, cs in enumerate(cands):
        is_by = bool(cs)
        det = any(annotate.is_composition_determined(c, peptide_length) for c in cs)
        r = {"is_by_any": int(is_by), "determined": int(det), "n_candidates": len(cs),
             "ladder_adjacent": EXCLUDED}
        r["is_by"], r["is_by_reason"] = (EXCLUDED, "determined") if det else (int(is_by), "")
        values = {
            "series": {1 if c["ion_type"] == "y" else 0 for c in cs},
            "index": {int(c["ion_index"]) for c in cs},
            "charge": {1 if int(c["charge"]) == 2 else 0 for c in cs},
            "ladder": {int(lm[0]) for lm in ladder[j]},
        }
        for a, vals in values.items():
            if not is_by:
                v, why = EXCLUDED, "not_by"
            elif det:
                v, why = EXCLUDED, "determined"
            elif a == "charge" and precursor_charge < 3:
                v, why = EXCLUDED, "z<3"
            elif _single(vals) is None:
                v, why = EXCLUDED, "ambiguous"
            else:
                v, why = int(_single(vals)), ""
            r[a], r[f"{a}_reason"] = v, why
        if r["ladder"] != EXCLUDED:
            adj = {int(lm[1]) for lm in ladder[j]}
            r["ladder_adjacent"] = int(_single(adj)) if _single(adj) is not None else EXCLUDED
        recs.append(r)
    return recs, {"n_nonadjacent_mass_pairs": n_nonadjacent}


def chance_counts(recs: list[dict]) -> dict[str, float]:
    """Positive counts per chance attribute for one (spectrum, peptide) labelling;
    composition-determined peaks are already outside every population."""
    out = {"is_by": 0, "is_b": 0, "is_y": 0, "charge2": 0, "ladder": 0}
    for lo, hi in CHANCE_INDEX_BINS:
        out[_bin_name(lo, hi)] = 0
    for r in recs:
        out["is_by"] += r["is_by"] == 1
        out["is_b"] += r["series"] == 0
        out["is_y"] += r["series"] == 1
        out["charge2"] += r["charge"] == 1
        out["ladder"] += r["ladder"] == 1
        k = r["index"]
        if k != EXCLUDED:
            for lo, hi in CHANCE_INDEX_BINS:
                if k >= lo and (hi is None or k <= hi):
                    out[_bin_name(lo, hi)] += 1
    return {k: float(v) for k, v in out.items()}


def _bin_name(lo, hi) -> str:
    return f"index_{lo}-{hi}" if hi is not None else f"index_{lo}+"


# --- Independent cross-check (pyteomics) -----------------------------------------------------

_INLINE_MOD_RE = re.compile(r"\([+-]?[0-9.]+\)")


def bare_sequence(stored_peptide: str, proforma: str) -> str:
    """The unmodified residue sequence. Some chunks store `peptides` with the
    dataset's inline modifications ("IIGDAAKN(+.98)QAAINPR"; local chunks 520
    and 572), so it is taken from the ProForma residue tokens and must equal
    the stored peptide with its "(...)" tags removed; anything else raises."""
    import annotate
    from_proforma = "".join(t[0] for t in annotate.proforma_residue_tokens(proforma) if t[0].isalpha())
    stripped = _INLINE_MOD_RE.sub("", stored_peptide)
    if stripped != from_proforma or not stripped.isalpha() or not stripped.isupper():
        raise ValueError(f"peptide {stored_peptide!r} does not match ProForma {proforma!r}")
    return from_proforma


def pyteomics_fragments(peptide: str, modifications: list[dict], cap: int,
                        formulas: dict[str, str] = CROSSCHECK_MOD_FORMULAS) -> list[tuple[str, int, int, float]]:
    """(series, k, charge, m/z) of every b/y ion, k = 1..L-1, charges 1..cap,
    from the bare peptide and the stored modification list: residue masses from
    pyteomics.mass.std_aa_mass, modification deltas from pyteomics Composition
    formulas, ion m/z from pyteomics.mass.fast_mass. Modified residues are
    written as placeholder letters with their own aa_mass entry."""
    from pyteomics import mass
    aa_mass = dict(mass.std_aa_mass)
    seq = list(peptide)
    placeholders: dict[tuple[str, str], str] = {}
    free = iter("abcdefghijklmnopqrstuvwxyz")
    for m in modifications:
        pos, name = int(m["position"]), str(m["mod_name"])
        if pos < 1 or pos > len(seq):
            raise ValueError(f"{peptide}: modification {m} is not on a residue (N-terminal mods unsupported)")
        if name not in formulas:
            raise ValueError(f"{peptide}: no formula for modification {name!r}")
        key = (peptide[pos - 1], name)
        if key not in placeholders:
            ph = next(free)
            while ph in aa_mass:
                ph = next(free)
            placeholders[key] = ph
            aa_mass[ph] = mass.std_aa_mass[key[0]] + mass.Composition(formula=formulas[name]).mass()
        seq[pos - 1] = placeholders[key]
    s = "".join(seq)
    out = []
    for z in range(1, cap + 1):
        for k in range(1, len(s)):
            out.append(("b", k, z, mass.fast_mass(s[:k], ion_type="b", charge=z, aa_mass=aa_mass)))
            out.append(("y", k, z, mass.fast_mass(s[-k:], ion_type="y", charge=z, aa_mass=aa_mass)))
    return out


def pyteomics_by_matches(mz, fragments: list[tuple[str, int, int, float]], tol: float
                         ) -> tuple[set[tuple], dict[tuple, float]]:
    """Every (peak, ion) pair, spectrum_utils' ppm definition (obs - theo) /
    theo * 1e6. Returns the match set {(peak, series, k, charge)} and the ppm
    of every pair within tol + 1 ppm (for the boundary check; a disagreement
    outside that band is fatal by construction)."""
    mz = np.asarray(mz, dtype=np.float64)
    theo = np.array([f[3] for f in fragments])
    ppm = (mz[:, None] - theo[None, :]) / theo[None, :] * 1e6
    matches = set()
    ppm_of = {}
    for j, i in np.argwhere(np.abs(ppm) <= tol + 1.0):
        s_, k, z, _m = fragments[i]
        key = (int(j), s_, int(k), int(z))
        ppm_of[key] = float(ppm[j, i])
        if abs(ppm[j, i]) <= tol:
            matches.add(key)
    return matches, ppm_of


def compare_matches(sus_cands: list[list[dict]], py_matches: set, ppm_of: dict, tol: float) -> dict:
    """spectrum_utils candidates vs the pyteomics match set. A disagreement whose
    pyteomics |ppm| lies within BOUNDARY_PPM of the tolerance is a boundary case;
    any other disagreement is fatal (the caller stops)."""
    sus = {(j, c["ion_type"], int(c["ion_index"]), int(c["charge"]))
           for j, cs in enumerate(sus_cands) for c in cs}
    diff = sorted(sus ^ py_matches)
    boundary, fatal = [], []
    for key in diff:
        p = ppm_of.get(key)
        rec = {"peak": key[0], "ion": f"{key[1]}{key[2]}+{key[3]}", "ppm": p,
               "side": "spectrum_utils only" if key in sus else "pyteomics only"}
        (boundary if p is not None and abs(abs(p) - tol) <= BOUNDARY_PPM else fatal).append(rec)
    return {"n_sus": len(sus), "n_pyteomics": len(py_matches), "n_agree": len(sus & py_matches),
            "boundary": boundary, "fatal": fatal}


def residue_mass_deltas(table: dict[str, float]) -> list[dict]:
    """InstaNovo's residue masses against pyteomics (std_aa_mass + UNIMOD
    formula), for every residue token of the table."""
    import re
    from pyteomics import mass
    rows = []
    for tok, m in table.items():
        if not tok[:1].isalpha():
            continue
        ref = mass.std_aa_mass[tok[0]]
        mod = re.search(r"UNIMOD:(\d+)", tok)
        if mod:
            ref += mass.Composition(formula=UNIMOD_FORMULAS[int(mod.group(1))]).mass()
        rows.append({"token": tok, "instanovo": float(m), "pyteomics": float(ref), "delta": float(m) - ref})
    return rows


# --- Labels stage (analysis --probe-labels) ---------------------------------------------------

def _spectrum_rows(meta: dict, s: int) -> np.ndarray:
    """Chunk token rows of spectrum s's peak tokens (position >= 1), in position order."""
    t2s = meta["token_to_spectrum"].numpy()
    pos = meta["token_to_position"].numpy()
    rows = np.flatnonzero((t2s == s) & (pos >= 1))
    rows = rows[np.argsort(pos[rows], kind="stable")]
    if not np.array_equal(pos[rows], np.arange(1, len(rows) + 1)):
        raise RuntimeError(f"spectrum {s}: peak positions are not 1..n")
    return rows


def intensity_ranks(intensity) -> np.ndarray:
    """1 = most intense; ties by peak index."""
    inten = np.asarray(intensity, dtype=np.float64)
    order = np.lexsort((np.arange(len(inten)), -inten))
    ranks = np.empty(len(inten), dtype=np.int64)
    ranks[order] = np.arange(1, len(inten) + 1)
    return ranks


def build_labels(root: Path, checkpoint: Path, log=print, crosscheck_n: int | None = None,
                 n_decoys: int | None = None, n_boot: int | None = None, per_chunk: int | None = None,
                 chunks=None) -> dict:
    """The labels stage: sample, labels at 20 and 10 ppm, pyteomics cross-check,
    decoy chance rates, contamination counts and the stored-label consistency
    check. Writes analysis/v1_8/{sample.json, labels_*ppm.parquet,
    crosscheck.json, chance.csv, labels_summary.json}. Stops (raises, after
    writing crosscheck.json) if the cross-check has a non-boundary disagreement."""
    import torch
    import annotate
    import instanovo_io
    import schema
    from analysis import bootstrap_indices, ratio_ci
    t_start = time.perf_counter()
    crosscheck_n = CROSSCHECK_N if crosscheck_n is None else crosscheck_n
    n_decoys = N_DECOYS if n_decoys is None else n_decoys
    n_boot = N_BOOT if n_boot is None else n_boot
    per_chunk = PER_CHUNK if per_chunk is None else per_chunk
    chunks = PROBE_CHUNKS if chunks is None else tuple(chunks)
    root = Path(root)
    od = out_dir(root)
    od.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "extract" / "manifest.json").read_text())
    by_idx = {int(c["idx"]): c for c in manifest["chunks"]}
    missing = [c for c in chunks if c not in by_idx or not all(str(L) in by_idx[c]["activations"] for L in LAYERS)]
    if missing:
        raise RuntimeError(f"chunks {missing} are not on disk with all four layers")
    table = instanovo_io.residue_mass_table(checkpoint)
    steps = residue_steps(table)
    timings = defaultdict(float)

    n_by_chunk = {}
    for c in chunks:
        meta = torch.load(root / "extract" / by_idx[c]["meta"], map_location="cpu", weights_only=False)
        n_by_chunk[c] = int(meta["n_spectra"])
        del meta
    sample = probe_sample(n_by_chunk, per_chunk=per_chunk, chunks=chunks)
    xc_rng = np.random.default_rng(CROSSCHECK_SEED)
    xc_set = {sample[i] for i in xc_rng.choice(len(sample), min(crosscheck_n, len(sample)), replace=False)}

    rows_by_tol: dict[float, list[dict]] = {t: [] for t in TOLERANCES_PPM}
    true_counts = {t: [] for t in TOLERANCES_PPM}
    decoy_means = {t: [] for t in TOLERANCES_PPM}
    nonadj = {t: 0 for t in TOLERANCES_PPM}
    spectra_meta = []
    xc_results = {t: [] for t in TOLERANCES_PPM}
    contamination = {"negatives": 0, "loss": 0, "isotope1": 0, "either": 0}
    consistency = {"stored_by_no_loss_within_cap": 0, "reproduced": 0, "failures": [],
                   "transitions": defaultdict(int)}
    inv_ion = {v: k for k, v in annotate.ION_TYPE_VOCAB.items()}
    n_no_decoys = 0

    for c in chunks:
        t0 = time.perf_counter()
        meta = torch.load(root / "extract" / by_idx[c]["meta"], map_location="cpu", weights_only=False)
        lab = torch.load(root / "annotation" / "labels" / f"chunk_{c:05d}.pt", map_location="cpu",
                         weights_only=False)
        if lab["total_tokens"] != meta["total_tokens"]:
            raise RuntimeError(f"chunk {c}: labels do not align with the extract metadata")
        timings["load"] += time.perf_counter() - t0
        for (cc, s) in [x for x in sample if x[0] == c]:
            prof, mods = meta["proforma_strings"][s], meta["modifications"][s]
            pep = bare_sequence(meta["peptides"][s], prof)
            mz, inten = meta["mz_arrays"][s], meta["intensity_arrays"][s]
            pmz, z = float(meta["precursor_mzs"][s]), int(meta["precursor_charges"][s])
            sid = int(meta["spectrum_ids"][s])
            rows = _spectrum_rows(meta, s)
            mz_np = np.asarray(mz, dtype=np.float64)
            if len(rows) != len(mz_np) or not np.allclose(lab["peak_mzs"][rows].numpy(), mz_np, rtol=0, atol=1e-3):
                raise RuntimeError(f"chunk {c} spectrum {s}: token rows do not match the stored peaks")
            L = len(pep)
            ranks = intensity_ranks(inten)
            group = pep.replace("I", "L")
            spectra_meta.append({"chunk": c, "spectrum": s, "spectrum_id": sid, "peptide_group": group,
                                 "precursor_charge": z, "max_ion_charge": max_ion_charge(z),
                                 "n_peaks": len(mz_np)})
            tokens = annotate.proforma_residue_tokens(prof)
            if not tokens[0][0].isalpha():
                raise RuntimeError(f"spectrum {sid}: N-terminal modification (Finding 6) in {prof!r}")
            try:
                decoys = annotate.peptide_decoys(tokens, n_decoys, np.random.default_rng([0, sid]),
                                                 exclude=[tokens])
            except RuntimeError:
                decoys = []
            n_no_decoys += not decoys
            decoy_inputs = [annotate.annotation_inputs_from_tokens(d, mods) for d in decoys]
            for tol in TOLERANCES_PPM:
                t0 = time.perf_counter()
                cands = by_candidates(prof, mz, inten, pmz, z, tol)
                timings["annotate"] += time.perf_counter() - t0
                recs, extra = by_peak_attributes(cands, mz_np, L, z, steps, tol)
                nonadj[tol] += extra["n_nonadjacent_mass_pairs"]
                for j, r in enumerate(recs):
                    rows_by_tol[tol].append({
                        "chunk": c, "spectrum": s, "spectrum_id": sid, "row": int(rows[j]), "position": j + 1,
                        "peptide_group": group, "mz": float(mz_np[j]), "intensity": float(inten[j]),
                        "intensity_rank": int(ranks[j]), "n_peaks": len(mz_np), "precursor_mz": pmz,
                        "precursor_charge": z, "max_ion_charge": max_ion_charge(z), **r})
                true_counts[tol].append(chance_counts(recs))
                t0 = time.perf_counter()
                if decoys:
                    acc: dict[str, float] = defaultdict(float)
                    for db, dp, _dm in decoy_inputs:
                        dc = by_candidates(dp, mz, inten, pmz, z, tol)
                        drecs, _ = by_peak_attributes(dc, mz_np, len(db), z, steps, tol)
                        for k, v in chance_counts(drecs).items():
                            acc[k] += v / len(decoys)
                    decoy_means[tol].append(dict(acc))
                else:
                    decoy_means[tol].append(None)
                timings["decoys"] += time.perf_counter() - t0
                if (c, s) in xc_set:
                    t0 = time.perf_counter()
                    frags = pyteomics_fragments(pep, mods, max_ion_charge(z))
                    pm, ppm_of = pyteomics_by_matches(mz_np, frags, tol)
                    res = compare_matches(cands, pm, ppm_of, tol)
                    res.update({"chunk": c, "spectrum": s, "spectrum_id": sid})
                    xc_results[tol].append(res)
                    timings["crosscheck"] += time.perf_counter() - t0
                if tol == PRIMARY_TOL:
                    t0 = time.perf_counter()
                    # contamination: is_by negatives (no no-loss monoisotopic b/y) that match a b/y
                    # ion with an H2O/NH3 loss or at 13C isotope 1
                    cc_cands = by_candidates(prof, mz, inten, pmz, z, tol, losses=True, max_isotope=1)
                    for r, cl in zip(recs, cc_cands, strict=True):
                        if r["is_by_any"]:
                            continue
                        contamination["negatives"] += 1
                        has_loss = any(x["neutral_loss"] and x["isotope"] == 0 for x in cl)
                        has_iso = any(x["isotope"] == 1 and not x["neutral_loss"] for x in cl)
                        contamination["loss"] += has_loss
                        contamination["isotope1"] += has_iso
                        contamination["either"] += bool(cl)
                    # consistency with the stored pipeline labels
                    for j, r in enumerate(recs):
                        row = rows[j]
                        t = inv_ion[int(lab["ion_type_ids"][row])]
                        consistency["transitions"][f"{t}->{'by' if r['is_by_any'] else 'none'}"] += 1
                        nl = int(lab["neutral_loss_ids"][row])
                        ch = int(lab["fragment_charges"][row])
                        if t in ("b", "y") and nl == 0 and ch <= max_ion_charge(z):
                            consistency["stored_by_no_loss_within_cap"] += 1
                            key = (t, int(lab["ion_indices"][row]), ch)
                            if any((x["ion_type"], int(x["ion_index"]), int(x["charge"])) == key for x in cands[j]):
                                consistency["reproduced"] += 1
                            elif len(consistency["failures"]) < 50:
                                consistency["failures"].append({"chunk": c, "spectrum": s, "position": j + 1,
                                                                "stored": f"{t}{key[1]}+{ch}"})
                    timings["contamination_consistency"] += time.perf_counter() - t0
        del meta, lab
        log(f"chunk {c}: {sum(1 for x in sample if x[0] == c)} spectra labelled "
            f"({time.perf_counter() - t_start:.0f} s so far)")

    # cross-check verdict
    xc_summary = {}
    for tol in TOLERANCES_PPM:
        res = xc_results[tol]
        xc_summary[str(tol)] = {
            "n_spectra": len(res), "n_sus": sum(r["n_sus"] for r in res),
            "n_pyteomics": sum(r["n_pyteomics"] for r in res), "n_agree": sum(r["n_agree"] for r in res),
            "boundary": [dict(r_b, chunk=r["chunk"], spectrum=r["spectrum"]) for r in res for r_b in r["boundary"]],
            "fatal": [dict(r_f, chunk=r["chunk"], spectrum=r["spectrum"]) for r in res for r_f in r["fatal"]]}
    deltas = residue_mass_deltas(table)
    crosscheck = {
        "spectra": sorted([list(x) for x in xc_set]), "seed": CROSSCHECK_SEED,
        "independence": "peptide and modifications from the stored peptides/modifications; residue masses "
                        "pyteomics.mass.std_aa_mass (also spectrum_utils' source); modification deltas from "
                        "pyteomics Composition formulas; ion m/z pyteomics.mass.fast_mass; brute-force matching",
        "mod_formulas": CROSSCHECK_MOD_FORMULAS, "by_tolerance": xc_summary,
        "residue_masses_instanovo_vs_pyteomics": {"max_abs_delta": max(abs(d["delta"]) for d in deltas),
                                                   "rows": deltas},
        "ok": all(not v["fatal"] for v in xc_summary.values()),
    }
    _atomic_write_text(od / "crosscheck.json", json.dumps(crosscheck, indent=1))
    if not crosscheck["ok"]:
        raise RuntimeError("V1-8 cross-check: spectrum_utils and pyteomics disagree away from the tolerance "
                           f"boundary; see {od / 'crosscheck.json'}; stopping before writing labels")

    # chance rates
    chance_rows = []
    for tol in TOLERANCES_PPM:
        keep = [i for i, d in enumerate(decoy_means[tol]) if d is not None]
        idx = bootstrap_indices(len(keep), n_boot, BOOT_SEED)
        for key in true_counts[tol][0]:
            t = np.array([true_counts[tol][i][key] for i in keep])
            d = np.array([decoy_means[tol][i][key] for i in keep])
            cf, lo, hi = ratio_ci(d, t, idx)
            chance_rows.append({"attribute": key, "tol_ppm": tol, "n_spectra": len(keep),
                                "true_total": t.sum(), "decoy_mean_total": d.sum(), "chance_fraction": cf,
                                "ci_low": lo, "ci_high": hi})
    _write_csv_atomic(od / "chance.csv", chance_rows)

    # labels
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    settings = {
        "ion_types": "by", "max_isotope": 0, "neutral_losses": "off",
        "max_ion_charge": "min(2, max(1, z - 1)), passed explicitly", "decoys": n_decoys,
        "ladder": "mass step |dmz - m_r/z| <= tol*1e-6*(mz_a + mz_b), same series and charge, residues from "
                  "InstaNovo's checkpoint table (N-terminal tags excluded)",
        "residue_steps": steps.tolist(), "checkpoint": str(checkpoint),
    }
    label_files = {}
    for tol in TOLERANCES_PPM:
        df = pd.DataFrame(rows_by_tol[tol])
        tbl = pa.Table.from_pandas(df, preserve_index=False)
        tbl = tbl.replace_schema_metadata({
            "schema_version": str(schema.PROBE_LABELS_SCHEMA_VERSION),
            "settings": json.dumps(settings | {"tol_ppm": tol})})
        path = od / f"labels_{int(tol)}ppm.parquet"
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(tbl, tmp)
        os.replace(tmp, path)
        label_files[str(tol)] = path.name
    sample_out = {
        "schema_version": schema.PROBE_LABELS_SCHEMA_VERSION,
        "rule": f"{per_chunk} spectra per chunk, chunks {list(chunks)}, np.random.default_rng({SAMPLE_SEED}) "
                "choice without replacement per chunk in chunk order, sorted",
        "n_spectra": len(sample), "n_peptide_groups": len({m["peptide_group"] for m in spectra_meta}),
        "spectra": spectra_meta, "caveats": list(CAVEATS),
    }
    _atomic_write_text(od / "sample.json", json.dumps(sample_out, indent=1))

    def pop_counts(rows):
        df = pd.DataFrame(rows)
        out = {"n_tokens": len(df)}
        for a in ATTRIBUTES:
            out[a] = {"population": int((df[a] != EXCLUDED).sum()), "positives_or_mean": float(df.loc[df[a] != EXCLUDED, a].mean()),
                      "excluded": {k: int(v) for k, v in df.loc[df[a] == EXCLUDED, f"{a}_reason"].value_counts().items()}}
        lad = df[(df["ladder"] != EXCLUDED) & (df["ladder_adjacent"] != EXCLUDED)]
        out["ladder_vs_adjacent"] = {"n": len(lad), "agree": int((lad["ladder"] == lad["ladder_adjacent"]).sum()),
                                     "mass_only": int(((lad["ladder"] == 1) & (lad["ladder_adjacent"] == 0)).sum()),
                                     "adjacent_only": int(((lad["ladder"] == 0) & (lad["ladder_adjacent"] == 1)).sum())}
        return out

    summary = {
        "schema_version": schema.PROBE_LABELS_SCHEMA_VERSION, "settings": settings,
        "n_spectra": len(sample), "n_spectra_without_decoys": n_no_decoys,
        "populations": {str(t): pop_counts(rows_by_tol[t]) for t in TOLERANCES_PPM},
        "nonadjacent_mass_pairs": {str(t): nonadj[t] for t in TOLERANCES_PPM},
        "contamination_20ppm": contamination,
        "stored_label_consistency_20ppm": {**{k: v for k, v in consistency.items() if k != "transitions"},
                                           "transitions": dict(consistency["transitions"])},
        "crosscheck_ok": crosscheck["ok"], "label_files": label_files,
        "timings_s": dict(timings) | {"total": time.perf_counter() - t_start},
        "caveats": list(CAVEATS),
    }
    _atomic_write_text(od / "labels_summary.json", json.dumps(summary, indent=1, default=float))
    return summary


def load_labels(root: Path, tol: float):
    import pandas as pd
    import pyarrow.parquet as pq
    import schema
    path = out_dir(root) / f"labels_{int(tol)}ppm.parquet"
    tbl = pq.read_table(path)
    meta = tbl.schema.metadata or {}
    ver = int(meta.get(b"schema_version", b"-1"))
    if ver != schema.PROBE_LABELS_SCHEMA_VERSION:
        raise ValueError(f"{path}: probe-labels schema {ver} != {schema.PROBE_LABELS_SCHEMA_VERSION}")
    df = tbl.to_pandas()
    assert isinstance(df, pd.DataFrame)
    return df


# --- Encoding (one layer, sampled tokens only) ----------------------------------------------------

def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """Exact float32 values of bf16 bit patterns (uint16)."""
    a = bits.astype(np.uint32)
    a <<= 16
    return a.view(np.float32)


def bf16_order_keys(bits: np.ndarray) -> np.ndarray:
    """uint16 keys whose order is the numeric order of the bf16 values; -0 and +0
    share a key. (bf16 has at most 65,536 values, so per-column ranks and AUROC
    can be computed by counting.)"""
    b = np.where(bits == 0x8000, 0, bits).astype(np.uint16)
    neg = (b & 0x8000) != 0
    return np.where(neg, 0xFFFF - b, b | 0x8000).astype(np.uint16)


def encode_rows(sae, acts, rows: np.ndarray, batch: int = ENCODE_BATCH):
    """Raw bf16 bits [n, d_model] and the SAE features (scipy CSR, float32) of
    `rows` of one chunk's activations, batch by batch: the full feature width
    never exists beyond one batch. Float32 results depend on the batch size at
    the ulp level (BLAS), so comparisons with other passes use a tolerance."""
    import scipy.sparse as sp
    import torch
    if acts.dtype != torch.bfloat16:
        raise TypeError(f"expected stored bf16 activations, got {acts.dtype}")
    sel = acts[torch.as_tensor(rows, dtype=torch.long)]
    bits = sel.view(torch.int16).numpy().view(np.uint16).copy()
    parts = []
    for start in range(0, len(rows), batch):
        x = sel[start:start + batch].to(torch.float32)
        with torch.inference_mode():
            f = sae.forward_inference(x)["features"]
        parts.append(sp.csr_matrix(f.numpy().astype(np.float32, copy=False)))
        del x, f
    feats = sp.vstack(parts, format="csr") if parts else sp.csr_matrix((0, sae.d_dict), dtype=np.float32)
    feats.eliminate_zeros()
    return bits, feats


def stream_layer(root: Path, layer: int, sae, labels, log=print, max_rss_gb: float | None = None,
                 chunks=None):
    """Raw bits and SAE features for every labelled token, in the labels' row
    order, one chunk at a time through evaluate.ChunkStream."""
    import scipy.sparse as sp
    import torch
    from evaluate import ChunkStream
    chunks = tuple(dict.fromkeys(labels["chunk"].to_numpy().tolist())) if chunks is None else tuple(chunks)
    stream = ChunkStream(extract_dir=root / "extract", annotation_dir=root / "annotation", target_layer=layer,
                         sae=sae, device="cpu", batch_size=ENCODE_BATCH, dtype=torch.float32,
                         chunk_indices=list(chunks))
    chunk_col = labels["chunk"].to_numpy()
    row_col = labels["row"].to_numpy()
    order_chunks = list(dict.fromkeys(chunk_col.tolist()))
    if order_chunks != [c for c in chunks if c in set(order_chunks)]:
        raise RuntimeError("labels are not in chunk order")
    bits_parts, feat_parts = [], []
    for c, acts in zip(chunks, stream.iter_activations(), strict=True):
        rows = row_col[chunk_col == c]
        if len(rows) and rows.max() >= acts.shape[0]:
            raise RuntimeError(f"chunk {c}: label rows exceed the activation rows")
        b, f = encode_rows(sae, acts, rows)
        bits_parts.append(b)
        feat_parts.append(f)
        del acts
        if max_rss_gb is not None:
            import build_dictionary
            log(f"  L{layer} chunk {c}: {len(rows)} tokens; " + build_dictionary.memory_check(max_rss_gb))
    return np.concatenate(bits_parts), sp.vstack(feat_parts, format="csr")


# --- Per-feature selection scores --------------------------------------------------------------

def _sparse_ranks(A):
    """Average ranks (1-based, ties averaged, zeros included) of the stored
    entries of each column of A (n x F), and each column's zero rank.
    Returns rows, cols, ranks of the stored entries, r0 [F], nnz [F]."""
    A = A.tocsc(copy=True)
    A.eliminate_zeros()
    n, F = A.shape
    nnz = np.diff(A.indptr)
    col = np.repeat(np.arange(F), nnz)
    v = A.data.astype(np.float64)
    order = np.lexsort((v, col))
    vs, cs, rs = v[order], col[order], A.indices[order]
    pos = np.arange(len(vs)) - A.indptr[:-1][cs]
    neg = np.bincount(cs, weights=(vs < 0).astype(np.float64), minlength=F)
    nzero = n - nnz
    raw = pos + 1 + np.where(vs > 0, nzero[cs], 0)
    if len(vs):
        new = np.ones(len(vs), bool)
        new[1:] = (cs[1:] != cs[:-1]) | (vs[1:] != vs[:-1])
        gid = np.cumsum(new) - 1
        starts = np.flatnonzero(new)
        ends = np.r_[starts[1:], len(vs)] - 1
        rank = ((raw[starts] + raw[ends]) / 2.0)[gid]
    else:
        rank = raw.astype(np.float64)
    r0 = neg + (nzero + 1) / 2.0
    return rs, cs, rank, r0, nnz


def sparse_feature_auroc(A, y) -> np.ndarray:
    """Per-column AUROC of a sparse matrix against binary y, zeros tied
    (= sklearn roc_auc_score of each dense column)."""
    y = np.asarray(y).astype(bool)
    n, F = A.shape
    n_pos = int(y.sum())
    n_neg = n - n_pos
    rs, cs, rank, r0, _nnz = _sparse_ranks(A)
    yp = y[rs].astype(np.float64)
    r_pos = np.bincount(cs, weights=rank * yp, minlength=F) + (n_pos - np.bincount(cs, weights=yp, minlength=F)) * r0
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _avg_ranks(t) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(np.asarray(t, dtype=np.float64), method="average")


def sparse_feature_spearman(A, t) -> np.ndarray:
    """Per-column Spearman rho of a sparse matrix against t, zeros tied
    (= scipy spearmanr of each dense column; 0 for a constant column)."""
    n, F = A.shape
    ry = _avg_ranks(t)
    m = (n + 1) / 2.0
    rs, cs, rank, r0, nnz = _sparse_ranks(A)
    ryr = ry[rs]
    sxy = np.bincount(cs, weights=rank * ryr, minlength=F) + r0 * (ry.sum() - np.bincount(cs, weights=ryr, minlength=F))
    sxx = np.bincount(cs, weights=rank * rank, minlength=F) + (n - nnz) * r0 * r0
    cov = sxy / n - m * m
    varx = sxx / n - m * m
    vary = (ry * ry).sum() / n - m * m
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = cov / np.sqrt(varx * vary)
    rho[~(varx > 1e-12)] = 0.0
    return rho


def _key_counts(keys_block: np.ndarray) -> np.ndarray:
    """[d_block, 65536] value counts per column of uint16 keys."""
    d = keys_block.shape[1]
    sub = keys_block.astype(np.int64) + (np.arange(d, dtype=np.int64) << 16)[None, :]
    return np.bincount(sub.ravel(), minlength=d << 16).reshape(d, 1 << 16)


def _key_block(bits: np.ndarray, rows: np.ndarray | None, s: int, block: int) -> np.ndarray:
    kb = bits[:, s:s + block] if rows is None else bits[rows, s:s + block]
    return bf16_order_keys(kb)


def code_feature_auroc(bits: np.ndarray, y, rows: np.ndarray | None = None, block: int = 32) -> np.ndarray:
    """Per-column AUROC of bf16 values (bit patterns [n, d], optionally only
    `rows`) against binary y, ties exact, by counting the 65,536 values."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    out = np.empty(bits.shape[1])
    for s in range(0, bits.shape[1], block):
        kb = _key_block(bits, rows, s, block)
        cp = _key_counts(kb[y]).astype(np.float64)
        cn = _key_counts(kb[~y]).astype(np.float64)
        below = np.cumsum(cn, axis=1) - cn
        out[s:s + kb.shape[1]] = (cp * (below + 0.5 * cn)).sum(1) / (n_pos * n_neg)
    return out


def code_feature_spearman(bits: np.ndarray, t, rows: np.ndarray | None = None, block: int = 32) -> np.ndarray:
    """Per-column Spearman rho of bf16 values (bit patterns [n, d], optionally
    only `rows`) against t (0 for a constant column)."""
    ry = _avg_ranks(t)
    ryc = ry - ry.mean()
    out = np.empty(bits.shape[1])
    for s in range(0, bits.shape[1], block):
        kb = _key_block(bits, rows, s, block)
        cnt = _key_counts(kb).astype(np.float64)
        avg = np.cumsum(cnt, axis=1) - cnt + (cnt + 1) / 2.0          # average rank of each key value
        d = kb.shape[1]
        rx = avg[np.arange(d)[None, :], kb.astype(np.int64)]            # [n, d]
        rxc = rx - rx.mean(0)
        num = (rxc * ryc[:, None]).sum(0)
        den = np.sqrt((rxc * rxc).sum(0) * (ryc * ryc).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            r = num / den
        r[~(den > 1e-12)] = 0.0
        out[s:s + d] = r
    return out


def selection_scores(task: str, stat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(score, direction): |AUROC - 0.5| or |rho|, and the sign to apply."""
    centred = stat - 0.5 if task == "binary" else stat
    return np.abs(centred), np.where(centred < 0, -1.0, 1.0)


def select_top(score: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores; ties broken by the lower index."""
    order = np.lexsort((np.arange(len(score)), -score))
    return order[:k]


# --- Folds, shuffles, fits -------------------------------------------------------------------------

def make_folds(strat: np.ndarray, groups: np.ndarray, n_folds: int | None = None, seed: int | None = None):
    """StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed) folds as
    (train, test) index arrays into the population."""
    from sklearn.model_selection import StratifiedGroupKFold
    _, g = np.unique(groups, return_inverse=True)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS if n_folds is None else n_folds, shuffle=True,
                              random_state=FOLD_SEED if seed is None else seed)
    return [(tr, te) for tr, te in cv.split(np.zeros(len(strat)), strat, g)]


def shuffle_within_groups(y: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """y permuted within each group (each group keeps its multiset of labels)."""
    y = np.asarray(y)
    out = y.copy()
    order = np.argsort(groups, kind="stable")
    g = np.asarray(groups)[order]
    bounds = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        out[idx] = y[idx][rng.permutation(b - a)]
    return out


def strat_label(attribute: str, y: np.ndarray) -> np.ndarray:
    return np.digitize(y, STRAT_INDEX_EDGES) if attribute == "index" else y.astype(int)


def _col_mean_std(X: np.ndarray, block: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    """Column mean and (population) std in float64, accumulated over row blocks
    so no full-size float64 temporary exists."""
    n = X.shape[0]
    s1 = np.zeros(X.shape[1])
    for a in range(0, n, block):
        s1 += X[a:a + block].sum(0, dtype=np.float64)
    mu = s1 / n
    s2 = np.zeros(X.shape[1])
    for a in range(0, n, block):
        d = X[a:a + block].astype(np.float64) - mu
        s2 += (d * d).sum(0)
    return mu, np.sqrt(s2 / n)


def _fit_linear(task: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, dict]:
    """Standardise on the training fold (in place), then L2 logistic regression
    (binary) or ridge (ordinal); returns test scores and fit info."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression, Ridge
    mu, sd = _col_mean_std(Xtr)
    mu, sd = mu.astype(Xtr.dtype), sd.astype(Xtr.dtype)
    sd[sd == 0] = 1
    Xtr -= mu
    Xtr /= sd
    Xte = (Xte - mu) / sd
    info = {}
    if task == "binary":
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = LogisticRegression(C=LOGREG_C, max_iter=LOGREG_MAX_ITER).fit(Xtr, ytr)
        info["converged"] = not any(issubclass(x.category, ConvergenceWarning) for x in w)
        info["n_iter"] = int(np.max(m.n_iter_))
        return m.decision_function(Xte).astype(np.float64), info
    m = Ridge(alpha=RIDGE_ALPHA).fit(Xtr, ytr.astype(np.float64))
    return m.predict(Xte).astype(np.float64), info


def _fit_input_only(task: str, Ftr, ytr, Fte) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    if task == "binary":
        m = HistGradientBoostingClassifier(random_state=0).fit(Ftr, ytr)
        return m.predict_proba(Fte)[:, 1].astype(np.float64)
    m = HistGradientBoostingRegressor(random_state=0).fit(Ftr, ytr.astype(np.float64))
    return m.predict(Fte).astype(np.float64)


def fold_metric(task: str, y: np.ndarray, score: np.ndarray) -> float:
    if task == "binary":
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, score))
    from scipy.stats import spearmanr
    if np.ptp(score) == 0:
        return 0.0
    return float(spearmanr(score, y).statistic)


def input_features(labels) -> np.ndarray:
    """The registered input-only features per token, float64 [n, 8]."""
    z = labels["precursor_charge"].to_numpy(np.float64)
    pmz = labels["precursor_mz"].to_numpy(np.float64)
    neutral = (pmz - PROTON_MASS) * z
    mz = labels["mz"].to_numpy(np.float64)
    rank = labels["intensity_rank"].to_numpy(np.float64)
    return np.column_stack([mz, np.log(np.maximum(labels["intensity"].to_numpy(np.float64), 1e-12)), rank,
                            rank / labels["n_peaks"].to_numpy(np.float64), pmz, z, neutral, mz / neutral])


class LayerMatrices:
    """One layer's inputs for the labelled tokens: raw bf16 bits, SAE CSR."""

    def __init__(self, bits: np.ndarray, feats):
        self.bits = bits
        self.feats = feats

    def raw_f32(self, idx: np.ndarray) -> np.ndarray:
        return bf16_bits_to_f32(self.bits[idx])


def run_fold(task: str, mats: LayerMatrices | None, F_in: np.ndarray | None, tok: np.ndarray, y: np.ndarray,
             train: np.ndarray, test: np.ndarray, probes=PROBES, timings: dict | None = None
             ) -> tuple[dict[str, np.ndarray], dict]:
    """Every requested probe on one fold. `tok` maps population rows to token
    rows of the layer matrices / input features. Returns test scores per probe
    and the selections (feature, score, direction) for the SAE and raw bases."""
    timings = timings if timings is not None else defaultdict(float)
    scores, sel = {}, {}
    ttr, tte = tok[train], tok[test]
    ytr = y[train]
    if mats is not None and any(p.startswith("sae") for p in probes):
        t0 = time.perf_counter()
        Atr = mats.feats[ttr]
        stat = sparse_feature_auroc(Atr, ytr) if task == "binary" else sparse_feature_spearman(Atr, ytr)
        sc, direction = selection_scores(task, stat)
        top = select_top(sc, K_SPARSE)
        sel["sae"] = [(int(f), float(sc[f]), float(direction[f])) for f in top]
        timings["select_sae"] += time.perf_counter() - t0
        Ate = mats.feats[tte]
        if "sae_1" in probes:
            f = top[0]
            scores["sae_1"] = direction[f] * Ate[:, f].toarray().ravel().astype(np.float64)
        if "sae_16" in probes:
            t0 = time.perf_counter()
            scores["sae_16"], _ = _fit_linear(task, Atr[:, top].toarray(), ytr, Ate[:, top].toarray())
            timings["fit_sae_16"] += time.perf_counter() - t0
        del Atr, Ate
    if mats is not None and any(p.startswith("raw") for p in probes):
        if "raw_1" in probes or "raw_16" in probes:
            t0 = time.perf_counter()
            stat = (code_feature_auroc(mats.bits, ytr, rows=ttr) if task == "binary"
                    else code_feature_spearman(mats.bits, ytr, rows=ttr))
            sc, direction = selection_scores(task, stat)
            top = select_top(sc, K_SPARSE)
            sel["raw"] = [(int(f), float(sc[f]), float(direction[f])) for f in top]
            timings["select_raw"] += time.perf_counter() - t0
            if "raw_1" in probes:
                scores["raw_1"] = direction[top[0]] * bf16_bits_to_f32(mats.bits[tte, top[0]]).astype(np.float64)
            if "raw_16" in probes:
                t0 = time.perf_counter()
                scores["raw_16"], _ = _fit_linear(task, bf16_bits_to_f32(mats.bits[np.ix_(ttr, top)]), ytr,
                                                  bf16_bits_to_f32(mats.bits[np.ix_(tte, top)]))
                timings["fit_raw_16"] += time.perf_counter() - t0
        if "raw_dense" in probes:
            t0 = time.perf_counter()
            Xtr = mats.raw_f32(ttr)
            scores["raw_dense"], info = _fit_linear(task, Xtr, ytr, mats.raw_f32(tte))
            sel["raw_dense_fit"] = info
            del Xtr
            timings["fit_raw_dense"] += time.perf_counter() - t0
    if F_in is not None and "input_only" in probes:
        t0 = time.perf_counter()
        scores["input_only"] = _fit_input_only(task, F_in[ttr], ytr, F_in[tte])
        timings["fit_input_only"] += time.perf_counter() - t0
    return scores, sel


# --- Bootstrap ------------------------------------------------------------------------------------

def fold_multiplicities(spectra_per_fold: list[np.ndarray], n_boot: int | None = None,
                        seed: int | None = None) -> list[np.ndarray]:
    """Per test fold, [n_boot, n_spectra_f] multiplicities of a resample of the
    fold's spectra with replacement; one rng for all folds, in fold order."""
    n_boot = N_BOOT if n_boot is None else n_boot
    rng = np.random.default_rng(BOOT_SEED if seed is None else seed)
    out = []
    for sp_ in spectra_per_fold:
        n = len(sp_)
        idx = rng.integers(0, n, size=(n_boot, n))
        counts = np.zeros((n_boot, n), dtype=np.int32)
        np.add.at(counts, (np.repeat(np.arange(n_boot), n), idx.ravel()), 1)
        out.append(counts)
    return out


def weighted_auroc(score: np.ndarray, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """AUROC under integer multiplicity weights W [B, n] (= roc_auc_score on the
    replicated data), ties counted half; one sort."""
    y = np.asarray(y).astype(bool)
    order = np.argsort(score, kind="mergesort")
    s = np.asarray(score)[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    Wo = np.atleast_2d(W)[:, order].astype(np.float64)
    yo = y[order]
    gp = np.add.reduceat(Wo * yo, starts, axis=1)
    gn = np.add.reduceat(Wo * ~yo, starts, axis=1)
    below = np.cumsum(gn, axis=1) - gn
    with np.errstate(invalid="ignore", divide="ignore"):
        return (gp * (below + 0.5 * gn)).sum(1) / (gp.sum(1) * gn.sum(1))


def _weighted_avg_ranks(Wo: np.ndarray, order: np.ndarray, starts: np.ndarray, gid: np.ndarray):
    gw = np.add.reduceat(Wo, starts, axis=1)
    avg = np.cumsum(gw, axis=1) - gw + (gw + 1) / 2.0
    r = np.empty_like(Wo)
    r[:, :] = avg[:, gid]
    out = np.empty_like(r)
    out[:, order] = r
    return out


def weighted_spearman(score: np.ndarray, t: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Spearman rho under integer multiplicity weights W [B, n] (= spearmanr on
    the replicated data)."""
    W = np.atleast_2d(W).astype(np.float64)

    def ranks(x):
        order = np.argsort(x, kind="mergesort")
        xs = np.asarray(x)[order]
        new = np.r_[True, xs[1:] != xs[:-1]]
        starts = np.flatnonzero(new)
        gid = np.cumsum(new) - 1
        return _weighted_avg_ranks(W[:, order], order, starts, gid)

    rx, ry = ranks(score), ranks(t)
    sw = W.sum(1, keepdims=True)
    mx = (W * rx).sum(1, keepdims=True) / sw
    my = (W * ry).sum(1, keepdims=True) / sw
    cov = (W * (rx - mx) * (ry - my)).sum(1)
    vx = (W * (rx - mx) ** 2).sum(1)
    vy = (W * (ry - my) ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(vx * vy)
    return np.where(vx > 1e-12, r, 0.0)


def bootstrap_metric(task: str, fold_scores: list[np.ndarray], fold_y: list[np.ndarray],
                     fold_tok_spec: list[np.ndarray], mults: list[np.ndarray], block: int = 100) -> np.ndarray:
    """Per resample, the mean over folds of the fold metric with the fold's
    spectra resampled (multiplicities `mults`; fold_tok_spec maps each test
    token to its spectrum's column in the fold's multiplicity matrix)."""
    B = mults[0].shape[0]
    total = np.zeros(B)
    fn = weighted_auroc if task == "binary" else weighted_spearman
    for sc, yy, ts, M in zip(fold_scores, fold_y, fold_tok_spec, mults, strict=True):
        for b0 in range(0, B, block):
            W = M[b0:b0 + block][:, ts]
            total[b0:b0 + block] += fn(sc, yy, W)
    return total / len(fold_scores)


def ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def recovered_fraction(task: str, m_s, m_r):
    """Share of raw dense's above-chance performance an SAE probe recovers:
    (M(S) - 0.5) / (M(R) - 0.5) for AUROC, M(S) / M(R) for rho (reported only)."""
    m_s, m_r = np.asarray(m_s, float), np.asarray(m_r, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (m_s - 0.5) / (m_r - 0.5) if task == "binary" else m_s / m_r


# --- Legibility -------------------------------------------------------------------------------------

def legibility(decodable: bool, gap_lo: float, gap_hi: float, delta: float) -> str:
    """The registered category at one k."""
    if not decodable:
        return "not decodable"
    if gap_hi <= delta:
        return "legible"
    if gap_lo > delta:
        return "not legible"
    return "undetermined"


def headline(cat_1: str, cat_16: str) -> str:
    if cat_1 == "legible":
        return "single-feature legible"
    if cat_16 == "legible":
        return "legible with 16 features"
    return cat_16


# --- Probe stage (analysis --probe) ----------------------------------------------------------------

def _population(labels, attribute: str, grouping: str):
    vals = labels[attribute].to_numpy()
    tok = np.flatnonzero(vals != EXCLUDED)
    y = vals[tok].astype(np.int64)
    spec = (labels["chunk"].to_numpy()[tok].astype(np.int64) << 20) + labels["spectrum"].to_numpy()[tok]
    groups = spec if grouping == "spectrum" else labels["peptide_group"].to_numpy()[tok]
    return tok, y, spec, groups


def prepare_configs(labels_by_tol: dict, attributes=ATTRIBUTES, configs=CONFIGS) -> dict:
    """Population, folds and bootstrap multiplicities per (attribute, config);
    layer-independent, so every layer and probe is paired on the same resamples."""
    out = {}
    for a in attributes:
        for grouping, tol in configs:
            tok, y, spec, groups = _population(labels_by_tol[tol], a, grouping)
            folds = make_folds(strat_label(a, y), groups)
            spectra_per_fold, tok_spec = [], []
            for _tr, te in folds:
                u, inv = np.unique(spec[te], return_inverse=True)
                spectra_per_fold.append(u)
                tok_spec.append(inv)
            out[(a, grouping, tol)] = {"tok": tok, "y": y, "spec": spec, "folds": folds,
                                       "tok_spec": tok_spec, "spectra_per_fold": spectra_per_fold}
    return out


def _run_config(task, mats, F_in, cfg, probes, y=None, timings=None, folds_subset=None):
    y = cfg["y"] if y is None else y
    fold_scores = {p: [] for p in probes}
    sels = []
    fold_ids = range(len(cfg["folds"])) if folds_subset is None else folds_subset
    for i in fold_ids:
        tr, te = cfg["folds"][i]
        sc, sel = run_fold(task, mats, F_in, cfg["tok"], y, tr, te, probes=probes, timings=timings)
        for p in probes:
            fold_scores[p].append(sc[p])
        sels.append(sel)
    return fold_scores, sels


def probe_layer_rows(layer, attribute, config, task, cfg, fold_scores, mults, null_vals, results_rows,
                     boot_store):
    """Point estimates, CIs and nulls per probe for one (attribute, layer, config);
    keeps each probe's resample vector in boot_store for paired differences."""
    grouping, tol = config
    fy = [cfg["y"][te] for _tr, te in cfg["folds"]]
    for p, scores in fold_scores.items():
        vals = [fold_metric(task, yy, s) for yy, s in zip(fy, scores, strict=True)]
        boot = bootstrap_metric(task, scores, fy, cfg["tok_spec"], mults)
        boot_store[(attribute, layer, grouping, tol, p)] = boot
        lo, hi = ci(boot)
        nv = null_vals.get(p, [])
        results_rows.append({
            "attribute": attribute, "layer": layer, "grouping": grouping, "tol_ppm": tol, "probe": p,
            "metric": "auroc" if task == "binary" else "spearman", "estimate": float(np.mean(vals)),
            "ci_low": lo, "ci_high": hi, "fold_values": json.dumps([round(v, 6) for v in vals]),
            "null_mean": float(np.mean(nv)) if nv else math.nan, "null_max": float(np.max(nv)) if nv else math.nan,
            "n_null": len(nv), "n_population": len(cfg["y"]),
            "positives_or_mean": float(np.mean(cfg["y"])), "n_spectra": int(sum(len(s) for s in cfg["spectra_per_fold"]))})


def legibility_rows(results_rows, boot_store, layers, attributes=ATTRIBUTES, configs=CONFIGS) -> list[dict]:
    """The registered categories plus the reported-only comparisons, per
    (attribute, layer, config); decodability always from the primary config."""
    res = {(r["attribute"], r["layer"], r["grouping"], r["tol_ppm"], r["probe"]): r for r in results_rows}
    rows = []
    for a in attributes:
        task = TASK[a]
        delta = DELTA[task]
        for L in layers:
            pg, pt = PRIMARY_CONFIG
            r_primary = res[(a, L, pg, pt, "raw_dense")]
            decodable = r_primary["ci_low"] > r_primary["null_max"]
            for grouping, tol in configs:
                key = (a, L, grouping, tol)
                bR = boot_store[key + ("raw_dense",)]
                row = {"attribute": a, "layer": L, "grouping": grouping, "tol_ppm": tol, "delta": delta,
                       "decodable": bool(decodable), "raw_dense_ci_low_primary": r_primary["ci_low"],
                       "raw_dense_null_max_primary": r_primary["null_max"],
                       "raw_dense": res[key + ("raw_dense",)]["estimate"]}
                cats = {}
                for k in (1, 16):
                    bS = boot_store[key + (f"sae_{k}",)]
                    gap = res[key + ("raw_dense",)]["estimate"] - res[key + (f"sae_{k}",)]["estimate"]
                    lo, hi = ci(bR - bS)
                    cats[k] = legibility(decodable, lo, hi, delta)
                    rec = recovered_fraction(task, res[key + (f"sae_{k}",)]["estimate"], row["raw_dense"])
                    rlo, rhi = ci(recovered_fraction(task, bS, bR))
                    row |= {f"sae_{k}": res[key + (f"sae_{k}",)]["estimate"], f"gap_{k}": gap,
                            f"gap_{k}_ci_low": lo, f"gap_{k}_ci_high": hi, f"category_{k}": cats[k],
                            f"recovered_{k}": float(rec), f"recovered_{k}_ci_low": rlo,
                            f"recovered_{k}_ci_high": rhi}
                row["headline"] = headline(cats[1], cats[16])
                for name, p1, p2 in (("sae16_minus_raw16", "sae_16", "raw_16"),
                                     ("raw_dense_minus_input", "raw_dense", "input_only"),
                                     ("sae16_minus_input", "sae_16", "input_only")):
                    d = res[key + (p1,)]["estimate"] - res[key + (p2,)]["estimate"]
                    lo, hi = ci(boot_store[key + (p1,)] - boot_store[key + (p2,)])
                    row |= {name: d, f"{name}_ci_low": lo, f"{name}_ci_high": hi}
                rows.append(row)
    # robustness: which cells change against the primary
    prim = {(r["attribute"], r["layer"]): r for r in rows if (r["grouping"], r["tol_ppm"]) == PRIMARY_CONFIG}
    for r in rows:
        p = prim[(r["attribute"], r["layer"])]
        r["changed_vs_primary"] = any(r[c] != p[c] for c in ("category_1", "category_16", "headline"))
    return rows


# --- Amendment 1 (2026-12-17): reading the results ---------------------------------------------
# Registered before any full-run result was read (RECORD.md, V1-8, Amendment 1). Reported only: the
# categories above are unchanged. R = raw dense, I = input-only, S = SAE-k.

OUTCOMES_FILE = "outcomes.csv"
F_I_MOST = 0.5          # "most of the gain": f_I above one half


def gain_recovered(m_s, m_r, m_i):
    """f_I = (M(S) - M(I)) / (M(R) - M(I)): the share of raw dense's gain over
    input-only that an SAE probe recovers (the same form for AUROC and rho)."""
    m_s, m_r, m_i = (np.asarray(x, float) for x in (m_s, m_r, m_i))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (m_s - m_i) / (m_r - m_i)


def raw_vs_input(lo: float, hi: float, delta: float) -> str:
    """R vs I from the paired 95% CI of R - I with the registered delta."""
    if lo > delta:
        return "greater"
    if hi < -delta:
        return "less"
    if lo >= -delta and hi <= delta:
        return "equivalent"
    return "undetermined"


def outcome(decodable: bool, r_vs_i: str, f_lo: float, f_hi: float) -> str:
    """The Amendment 1 outcome: a, b, 'a or b' (f_I CI straddles one half), c
    (R equivalent to or below I: run the fault checks), undetermined, or not decodable."""
    if not decodable:
        return "not decodable"
    if r_vs_i == "greater":
        if f_lo > F_I_MOST:
            return "a"
        if f_hi < F_I_MOST:
            return "b"
        return "a or b"
    if r_vs_i in ("equivalent", "less"):
        return "c"
    return "undetermined"


def outcome_rows(results_rows, boot_store, layers, attributes=ATTRIBUTES, configs=CONFIGS) -> list[dict]:
    """Per (attribute, layer, config): R - I with its paired CI, R vs I, f_I for
    SAE-16 and SAE-1 (only where R > I, i.e. the CI lower bound of R - I exceeds
    delta; otherwise not defined, the denominator being near zero or negative),
    and the outcome from SAE-16. Decodability from the primary config, as for
    the categories."""
    res = {(r["attribute"], r["layer"], r["grouping"], r["tol_ppm"], r["probe"]): r for r in results_rows}
    rows = []
    for a in attributes:
        delta = DELTA[TASK[a]]
        for L in layers:
            pg, pt = PRIMARY_CONFIG
            rp = res[(a, L, pg, pt, "raw_dense")]
            decodable = rp["ci_low"] > rp["null_max"]
            for grouping, tol in configs:
                key = (a, L, grouping, tol)
                est = {p: res[key + (p,)]["estimate"] for p in ("raw_dense", "input_only", "sae_16", "sae_1")}
                bR, bI = boot_store[key + ("raw_dense",)], boot_store[key + ("input_only",)]
                lo, hi = ci(bR - bI)
                rvi = raw_vs_input(lo, hi, delta)
                row = {"attribute": a, "layer": L, "grouping": grouping, "tol_ppm": tol, "delta": delta,
                       "decodable": bool(decodable), "raw_dense": est["raw_dense"],
                       "input_only": est["input_only"], "raw_minus_input": est["raw_dense"] - est["input_only"],
                       "raw_minus_input_ci_low": lo, "raw_minus_input_ci_high": hi, "raw_vs_input": rvi,
                       "f_I_defined": rvi == "greater"}
                for k in (16, 1):
                    if rvi == "greater":
                        f = float(gain_recovered(est[f"sae_{k}"], est["raw_dense"], est["input_only"]))
                        flo, fhi = ci(gain_recovered(boot_store[key + (f"sae_{k}",)], bR, bI))
                    else:
                        f, flo, fhi = math.nan, math.nan, math.nan
                    row |= {f"sae_{k}": est[f"sae_{k}"], f"f_I_{k}": f, f"f_I_{k}_ci_low": flo,
                            f"f_I_{k}_ci_high": fhi}
                row["outcome"] = outcome(decodable, rvi, row["f_I_16_ci_low"], row["f_I_16_ci_high"])
                rows.append(row)
    return rows


def load_probe_results(root: Path, layers=LAYERS) -> tuple[list[dict], dict]:
    """probe_results.csv rows and the bootstrap vectors from the saved aggregate
    units, each unit checked against the current inputs, settings and SAE checkpoint."""
    import csv
    od = out_dir(root)
    with open(od / "probe_results.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    floats = ("estimate", "ci_low", "ci_high", "null_mean", "null_max", "tol_ppm")
    for r in rows:
        r["layer"] = int(r["layer"])
        for c in floats:
            r[c] = float(r[c]) if r[c] != "" else math.nan
    fp_parts = run_fingerprint_parts(root)
    udir = od / UNITS_SUBDIR
    boot_store = {}
    for L in layers:
        fp_parts[f"sae_L{L}"] = sha256_16(root / "sae" / f"layer_{L}" / "seed_0" / "checkpoint.pt")
        fp_layer = _fingerprint(fp_parts | {"layer": L})
        for a in ATTRIBUTES:
            for grouping, tol in CONFIGS:
                path = udir / _unit_name(f"L{L}", a, grouping, tol, "agg")
                got = load_unit(path, fp_layer)
                if got is None:
                    raise FileNotFoundError(f"missing aggregate unit {path}; finish the probe run first")
                for p, v in got[0].items():
                    boot_store[(a, L, grouping, tol, p)] = v
    return rows, boot_store


def write_outcomes(root: Path, layers=LAYERS) -> list[dict]:
    """analysis --probe-outcomes: outcomes.csv from the finished probe run (nothing is refitted)."""
    rows, boot_store = load_probe_results(root, layers)
    out = outcome_rows(rows, boot_store, tuple(layers))
    _write_csv_atomic(out_dir(root) / OUTCOMES_FILE, out)
    return out


# --- Amendment 2 (2026-12-28, post hoc): within-spectrum AUROC -------------------------------------
# Committed before anything here was computed (RECORD.md, V1-8, Amendment 2). Input-only sees no other
# peaks, while an encoder token attends to the whole spectrum, so pooled R - I can reflect spectrum
# quality. Here only positive-negative pairs of the same spectrum count. The test scores come from
# the saved units; nothing is refitted.

WITHIN_FILE = "within_spectrum.csv"
WITHIN_ATTRIBUTES = ("ladder", "series", "is_by", "charge")
WITHIN_PROBES = ("raw_dense", "input_only", "sae_16", "raw_16")
WITHIN_MIN_GAIN = 0.02      # the peak-level claim needs the CI lower bound of R - I above this


def within_group_pairs(score, y, group: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Per group (codes 0..n_groups-1): the Mann-Whitney count U (pairs the
    positive wins, ties one half) and the number of positive-negative pairs,
    counting only pairs inside the group."""
    y = np.asarray(y).astype(bool)
    score, group = np.asarray(score), np.asarray(group)
    pairs = (np.bincount(group, weights=y, minlength=n_groups)
             * np.bincount(group, weights=~y, minlength=n_groups))
    if len(y) == 0:
        return np.zeros(n_groups), pairs
    order = np.lexsort((score, group))
    s, g, yo = score[order], group[order], y[order]
    starts = np.flatnonzero(np.r_[True, (g[1:] != g[:-1]) | (s[1:] != s[:-1])])
    gp = np.add.reduceat(yo.astype(np.float64), starts)
    gn = np.add.reduceat((~yo).astype(np.float64), starts)
    tie_group = g[starts]
    neg_before = np.cumsum(gn) - gn
    first = np.flatnonzero(np.r_[True, tie_group[1:] != tie_group[:-1]])
    neg_before -= np.repeat(neg_before[first], np.diff(np.r_[first, len(starts)]))
    return np.bincount(tie_group, weights=gp * (neg_before + 0.5 * gn), minlength=n_groups), pairs


def within_metric(fold_u: list[np.ndarray], fold_pairs: list[np.ndarray], mults: list[np.ndarray]
                  ) -> tuple[float, np.ndarray]:
    """Mean over folds of sum(U) / sum(pairs), and its bootstrap vector. A
    spectrum drawn m times counts its own pairs m times (copies are not paired
    with each other)."""
    est = float(np.mean([u.sum() / t.sum() for u, t in zip(fold_u, fold_pairs, strict=True)]))
    boot = np.mean([(M @ u) / (M @ t) for u, t, M in zip(fold_u, fold_pairs, mults, strict=True)], axis=0)
    return est, boot


def _spectrum_codes(ids: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Codes of the spectrum ids that agree with the bootstrap columns; raises
    unless spectrum_id and the fold's spectra correspond one to one."""
    pairs = np.unique(np.column_stack([np.unique(ids, return_inverse=True)[1], cols]), axis=0)
    if len(np.unique(pairs[:, 0])) != len(pairs) or len(np.unique(pairs[:, 1])) != len(pairs):
        raise RuntimeError("spectrum_id does not match the folds' spectra one to one")
    return cols


def saved_fold_scores(root: Path, layer: int, attribute: str, probes, cfg, fp_input: str, fp_layer: str,
                      fold_values: dict[str, list[float]]) -> dict[str, list[np.ndarray]]:
    """Test scores per probe and fold (primary config) from the saved units,
    checked against the fold metrics the run reported."""
    udir = out_dir(root) / UNITS_SUBDIR
    grouping, tol = PRIMARY_CONFIG
    out = {}
    for p in probes:
        scope, fp = ("input", fp_input) if p == "input_only" else (f"L{layer}", fp_layer)
        out[p] = []
        for i, (_tr, te) in enumerate(cfg["folds"]):
            path = udir / _unit_name(scope, attribute, grouping, tol, "real", i)
            got = load_unit(path, fp)
            if got is None:
                raise FileNotFoundError(f"missing fold unit {path}; finish the probe run first")
            sc = got[0][p]
            if abs(fold_metric(TASK[attribute], cfg["y"][te], sc) - fold_values[p][i]) > 2e-6:
                raise RuntimeError(f"{path}: {p} scores do not reproduce the reported fold metric")
            out[p].append(sc)
    return out


def _primary_results(root: Path, layers) -> tuple[dict, dict, dict]:
    """(probe_results rows by (attribute, layer, probe) for the primary config, bootstrap vectors,
    fingerprints by layer plus "input")."""
    rows, boot_store = load_probe_results(root, layers)
    res = {(r["attribute"], r["layer"], r["probe"]): r for r in rows
           if (r["grouping"], r["tol_ppm"]) == PRIMARY_CONFIG}
    parts = run_fingerprint_parts(root)
    fps: dict = {"input": _fingerprint(parts)}
    for L in layers:
        parts[f"sae_L{L}"] = sha256_16(root / "sae" / f"layer_{L}" / "seed_0" / "checkpoint.pt")
        fps[L] = _fingerprint(parts | {"layer": L})
    return res, boot_store, fps


def write_within(root: Path, layers=LAYERS) -> list[dict]:
    """analysis --probe-within: within-spectrum AUROC per (attribute, pair rule, layer)."""
    root = Path(root)
    labels = load_labels(root, PRIMARY_TOL)
    cfgs = prepare_configs({PRIMARY_TOL: labels}, WITHIN_ATTRIBUTES, (PRIMARY_CONFIG,))
    res, _boots, fps = _primary_results(root, tuple(layers))
    rows = []
    for a in WITHIN_ATTRIBUTES:
        cfg = cfgs[(a, *PRIMARY_CONFIG)]
        mults = fold_multiplicities(cfg["spectra_per_fold"])
        ids = labels["spectrum_id"].to_numpy()[cfg["tok"]]
        series = labels["series"].to_numpy()[cfg["tok"]]
        cols = [_spectrum_codes(ids[te], ts) for (_tr, te), ts in zip(cfg["folds"], cfg["tok_spec"], strict=True)]
        for pair_rule in ("same_spectrum", "same_spectrum_and_series") if a == "ladder" else ("same_spectrum",):
            for L in layers:
                fv = {p: json.loads(res[(a, L, p)]["fold_values"]) for p in WITHIN_PROBES}
                scores = saved_fold_scores(root, L, a, WITHIN_PROBES, cfg, fps["input"], fps[L], fv)
                est, boot, fold_pairs, n_unknown = {}, {}, [], 0
                for p in WITHIN_PROBES:
                    fold_u, fold_pairs, n_unknown = [], [], 0
                    for (_tr, te), col, sc in zip(cfg["folds"], cols, scores[p], strict=True):
                        n = int(col.max()) + 1
                        u, t = np.zeros(n), np.zeros(n)
                        y = cfg["y"][te]
                        if pair_rule == "same_spectrum":
                            u, t = within_group_pairs(sc, y, col, n)
                        else:
                            n_unknown += int((series[te] == EXCLUDED).sum())
                            for s in (0, 1):
                                m = series[te] == s
                                du, dt = within_group_pairs(sc[m], y[m], col[m], n)
                                u, t = u + du, t + dt
                        fold_u.append(u)
                        fold_pairs.append(t)
                    est[p], boot[p] = within_metric(fold_u, fold_pairs, mults)
                row = {"attribute": a, "pairs": pair_rule, "layer": L,
                       "n_spectra": int(sum(len(t) for t in fold_pairs)),
                       "n_spectra_with_pairs": int(sum((t > 0).sum() for t in fold_pairs)),
                       "n_pairs": int(sum(t.sum() for t in fold_pairs)),
                       "n_peaks": len(cfg["y"]), "n_peaks_series_unknown": n_unknown}
                for p in WITHIN_PROBES:
                    lo, hi = ci(boot[p])
                    row |= {p: est[p], f"{p}_ci_low": lo, f"{p}_ci_high": hi, f"{p}_pooled": res[(a, L, p)]["estimate"]}
                for name, p1, p2 in (("raw_minus_input", "raw_dense", "input_only"),
                                     ("sae16_minus_raw16", "sae_16", "raw_16"),
                                     ("sae16_minus_input", "sae_16", "input_only")):
                    lo, hi = ci(boot[p1] - boot[p2])
                    row |= {name: est[p1] - est[p2], f"{name}_ci_low": lo, f"{name}_ci_high": hi}
                holds = row["raw_minus_input_ci_low"] > WITHIN_MIN_GAIN
                f, flo, fhi = math.nan, math.nan, math.nan
                if holds:
                    f = float(gain_recovered(est["sae_16"], est["raw_dense"], est["input_only"]))
                    flo, fhi = ci(gain_recovered(boot["sae_16"], boot["raw_dense"], boot["input_only"]))
                row |= {"peak_level_claim": holds, "f_I_16": f, "f_I_16_ci_low": flo, "f_I_16_ci_high": fhi}
                rows.append(row)
    both = {L: all(r["peak_level_claim"] for r in rows if r["attribute"] == "ladder" and r["layer"] == L)
            for L in layers}
    for r in rows:
        r["ladder_claim_both_versions"] = both[r["layer"]] if r["attribute"] == "ladder" else ""
    _write_csv_atomic(out_dir(root) / WITHIN_FILE, rows)
    return rows


# --- Index fault checks (Amendment 1; run under Amendment 2, reported as checks only) ----------------

INDEX_CHECKS_FILE = "index_fault_checks.csv"
INDEX_CHECKS = ("nonlinear_raw_dense", "context_tokens")
PRECURSOR_COLUMNS = ("precursor_mz", "precursor_charge", "precursor_neutral_mass")


def latent_rows(root: Path, labels, chunks) -> np.ndarray:
    """Per labelled token, the chunk row of its spectrum's latent token
    (position 0), checked against the extract metadata."""
    from evaluate import ChunkStream
    import torch
    stream = ChunkStream(extract_dir=root / "extract", annotation_dir=root / "annotation", target_layer=LAYERS[0],
                         sae=None, device="cpu", batch_size=ENCODE_BATCH, dtype=torch.float32,
                         chunk_indices=list(chunks))
    rows = labels["row"].to_numpy() - labels["position"].to_numpy()
    chunk_col, spec = labels["chunk"].to_numpy(), labels["spectrum"].to_numpy()
    for c, meta in zip(chunks, stream.iter_metadata(), strict=True):
        m = chunk_col == c
        r = rows[m]
        if (r < 0).any() or (meta["token_to_position"].numpy()[r] != 0).any() \
                or (meta["token_to_spectrum"].numpy()[r] != spec[m]).any():
            raise RuntimeError(f"chunk {c}: latent rows do not match the extract metadata")
    return rows


def raw_rows(root: Path, layer: int, chunks, wanted: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Raw bf16 bits of the wanted rows per chunk, one chunk at a time, no SAE."""
    import torch
    from evaluate import ChunkStream
    stream = ChunkStream(extract_dir=root / "extract", annotation_dir=root / "annotation", target_layer=layer,
                         sae=None, device="cpu", batch_size=ENCODE_BATCH, dtype=torch.float32,
                         chunk_indices=list(chunks))
    out = {}
    for c, acts in zip(chunks, stream.iter_activations(), strict=True):
        if acts.dtype != torch.bfloat16:
            raise TypeError(f"expected stored bf16 activations, got {acts.dtype}")
        out[c] = acts[torch.as_tensor(wanted[c], dtype=torch.long)].view(torch.int16).numpy().view(np.uint16).copy()
        del acts
    return out


def run_index_checks(root: Path, layers=LAYERS, log=print, max_rss_gb: float | None = None) -> list[dict]:
    """analysis --probe-index-checks: the two Amendment 1 fault checks for index,
    primary config, the registered folds and bootstrap. Resumable per fold."""
    import build_dictionary
    root = Path(root)
    t_start = time.perf_counter()
    labels = load_labels(root, PRIMARY_TOL)
    F_in = input_features(labels)
    cfg = prepare_configs({PRIMARY_TOL: labels}, ("index",), (PRIMARY_CONFIG,))[("index", *PRIMARY_CONFIG)]
    mults = fold_multiplicities(cfg["spectra_per_fold"])
    res, boots, fps = _primary_results(root, tuple(layers))
    tok, y = cfg["tok"], cfg["y"]
    pop = labels.iloc[tok]
    chunks = list(dict.fromkeys(pop["chunk"].to_numpy().tolist()))
    lat = latent_rows(root, pop, chunks)
    chunk_col, row_col = pop["chunk"].to_numpy(), pop["row"].to_numpy()
    prec = F_in[tok][:, [INPUT_FEATURES.index(c) for c in PRECURSOR_COLUMNS]].astype(np.float32)
    udir = out_dir(root) / UNITS_SUBDIR
    fy = [y[te] for _tr, te in cfg["folds"]]
    out, align = [], {}
    for L in layers:
        wanted = {c: np.concatenate([row_col[chunk_col == c], lat[chunk_col == c]]) for c in chunks}
        got = raw_rows(root, L, chunks, wanted)
        peak = np.concatenate([got[c][:len(got[c]) // 2] for c in chunks])
        latent = np.concatenate([got[c][len(got[c]) // 2:] for c in chunks])
        del got
        log(f"L{L}: {len(peak)} peak tokens read ({time.perf_counter() - t_start:.0f} s); "
            + build_dictionary.memory_check(max_rss_gb))
        # the tokens are the registered ones: refitting fold 0 of the registered raw dense probe
        # must give the scores saved by the main run
        fv = {"raw_dense": json.loads(res[("index", L, "raw_dense")]["fold_values"])}
        saved = saved_fold_scores(root, L, "index", ("raw_dense",), cfg, fps["input"], fps[L], fv)["raw_dense"][0]
        tr, te = cfg["folds"][0]
        again, _ = _fit_linear("ordinal", bf16_bits_to_f32(peak[tr]), y[tr], bf16_bits_to_f32(peak[te]))
        align[L] = float(np.max(np.abs(again - saved)))
        if align[L] > 1e-2:
            raise RuntimeError(f"L{L}: raw dense fold 0 does not reproduce the saved scores (max |d| {align[L]:.3g})")
        for name in INDEX_CHECKS:
            fp = _fingerprint({"base": fps[L], "check": name, "precursor": list(PRECURSOR_COLUMNS)})
            scores = []
            for i, (tr, te) in enumerate(cfg["folds"]):
                def compute(tr=tr, te=te, name=name):
                    Xtr, Xte = bf16_bits_to_f32(peak[tr]), bf16_bits_to_f32(peak[te])
                    if name == "nonlinear_raw_dense":
                        return {"score": _fit_input_only("ordinal", Xtr, y[tr], Xte)}, {}
                    Xtr = np.hstack([Xtr, bf16_bits_to_f32(latent[tr]), prec[tr]])
                    Xte = np.hstack([Xte, bf16_bits_to_f32(latent[te]), prec[te]])
                    return {"score": _fit_linear("ordinal", Xtr, y[tr], Xte)[0]}, {"n_inputs": Xtr.shape[1]}
                arrays, _ = unit(udir / f"check_index_L{L}_{name}_f{i}.npz", fp, compute)
                scores.append(arrays["score"])
                log(f"L{L} {name} fold {i} ({time.perf_counter() - t_start:.0f} s); "
                    + build_dictionary.memory_check(max_rss_gb))
            vals = [fold_metric("ordinal", yy, s) for yy, s in zip(fy, scores, strict=True)]
            boot = bootstrap_metric("ordinal", scores, fy, cfg["tok_spec"], mults)
            key = ("index", L, *PRIMARY_CONFIG)
            est, bI, bR = float(np.mean(vals)), boots[key + ("input_only",)], boots[key + ("raw_dense",)]
            lo, hi = ci(boot)
            dlo, dhi = ci(boot - bI)
            rlo, rhi = ci(boot - bR)
            m_i, m_r = res[("index", L, "input_only")]["estimate"], res[("index", L, "raw_dense")]["estimate"]
            out.append({"attribute": "index", "layer": L, "check": name, "metric": "spearman", "estimate": est,
                        "ci_low": lo, "ci_high": hi, "fold_values": json.dumps([round(v, 6) for v in vals]),
                        "input_only": m_i, "check_minus_input": est - m_i, "check_minus_input_ci_low": dlo,
                        "check_minus_input_ci_high": dhi, "delta": DELTA["ordinal"],
                        "check_vs_input": raw_vs_input(dlo, dhi, DELTA["ordinal"]), "raw_dense": m_r,
                        "check_minus_raw_dense": est - m_r, "check_minus_raw_dense_ci_low": rlo,
                        "check_minus_raw_dense_ci_high": rhi, "n_population": len(y),
                        "n_spectra": int(sum(len(s) for s in cfg["spectra_per_fold"])),
                        "raw_dense_refit_max_abs_diff": align[L]})
    _write_csv_atomic(out_dir(root) / INDEX_CHECKS_FILE, out)
    log(f"done ({time.perf_counter() - t_start:.0f} s); " + build_dictionary.memory_check(max_rss_gb))
    return out


def _dictionary_context(root: Path, layer: int) -> dict[int, dict]:
    import pandas as pd
    path = root / "dictionary" / f"layer_{layer}.parquet"
    if not path.exists():
        return {}
    df = pd.read_parquet(path, columns=["feature_idx", "concept_1", "f1_dom_1", "reliable_concept_1",
                                       "reliable_f1_dom_1", "description"])
    return {int(r.feature_idx): r._asdict() for r in df.itertuples(index=False)}


# --- Resumable units -------------------------------------------------------------------------------
# The probe stage saves every unit of work as it finishes, under analysis/v1_8/units/:
#   fold units  - one fold of one fit run: (input-only | layer, attribute, config, real | shuffle i, fold);
#                 real runs keep the test scores and selections, shuffles the fold metric per probe;
#   agg units   - one (layer, attribute, config): results rows, bootstrap vectors, selections, fit info.
# Each unit is written to a temp file, fsynced and renamed (os.replace), and carries the
# fingerprint of its inputs (labels, sample, registered settings; the layer's SAE checkpoint for
# layer units). A restart loads every unit whose fingerprint matches, computes only the missing
# ones, and raises on a unit with a different fingerprint. Results are always taken from the saved
# unit, also right after computing it, so an interrupted-and-resumed run follows the same path as
# an uninterrupted one. Every random draw is seeded per unit (folds, shuffles, bootstrap
# multiplicities per (attribute, config), HistGradientBoosting random_state), so no unit depends
# on what ran before it.

UNITS_SUBDIR = "units"


def registered_settings() -> dict:
    """Every setting a probe number depends on (read at call time)."""
    return {"attributes": list(ATTRIBUTES), "task": TASK, "configs": [list(c) for c in CONFIGS],
            "probes": list(PROBES), "k": K_SPARSE, "n_folds": N_FOLDS, "fold_seed": FOLD_SEED,
            "n_shuffles": N_SHUFFLES, "shuffle_seed": SHUFFLE_SEED, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
            "strat_index_edges": list(STRAT_INDEX_EDGES), "logreg_c": LOGREG_C,
            "logreg_max_iter": LOGREG_MAX_ITER, "ridge_alpha": RIDGE_ALPHA,
            "input_features": list(INPUT_FEATURES), "encode_batch": ENCODE_BATCH}


def _fingerprint(parts: dict) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def run_fingerprint_parts(root: Path) -> dict:
    od = out_dir(root)
    parts = {f"labels_{int(t)}ppm": sha256_16(od / f"labels_{int(t)}ppm.parquet") for t in TOLERANCES_PPM}
    parts["sample"] = sha256_16(od / "sample.json")
    parts["settings"] = _fingerprint(registered_settings())
    return parts


def code_state() -> dict:
    """The code a run used: git HEAD, uncommitted paths under src/, and the
    sha256 of src/probe.py (unit fingerprints cover inputs and settings, not
    code, so the summary records the code at the start and at the end)."""
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    out: dict = {"probe_py_sha256_16": sha256_16(Path(__file__).resolve())}
    try:
        out["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                       check=True).stdout.strip()
        out["uncommitted_src"] = sorted(
            line[3:] for line in subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=repo,
                                                capture_output=True, text=True, check=True).stdout.splitlines())
    except (OSError, subprocess.CalledProcessError) as exc:
        out["commit"] = f"unavailable: {exc}"
    return out


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_unit(path: Path, fingerprint: str, arrays: dict[str, np.ndarray], meta: dict) -> None:
    """Write a unit atomically: temp file, flush + fsync, os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    header = json.dumps({"fingerprint": fingerprint, "meta": meta}, default=_json_default)
    with open(tmp, "wb") as fh:
        np.savez(fh, __header__=np.array(header), **{f"a_{k}": v for k, v in arrays.items()})
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_unit(path: Path, fingerprint: str) -> tuple[dict, dict] | None:
    """(arrays, meta) of a saved unit, None if absent; raises if it is unreadable or
    was made from different inputs or settings."""
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["__header__"]))
            arrays = {k[2:]: z[k] for k in z.files if k.startswith("a_")}
    except Exception as exc:
        raise RuntimeError(f"unit {path} is unreadable ({exc}); move the units directory away to recompute") from exc
    if header["fingerprint"] != fingerprint:
        raise RuntimeError(f"unit {path} was made from other inputs or settings (fingerprint "
                           f"{header['fingerprint']}, now {fingerprint}); move the units directory away "
                           "to recompute")
    return arrays, header["meta"]


def unit(path: Path, fingerprint: str, compute, counter: dict | None = None) -> tuple[dict, dict]:
    """The saved unit at `path`, computing and saving it first if absent."""
    got = load_unit(path, fingerprint)
    if got is None:
        arrays, meta = compute()
        save_unit(path, fingerprint, arrays, meta)
        got = load_unit(path, fingerprint)
        if counter is not None:
            counter["computed"] += 1
    elif counter is not None:
        counter["loaded"] += 1
    return got


def _unit_name(scope: str, a: str, grouping: str, tol: float, run: str, fold: int | None = None) -> str:
    return f"{scope}_{a}_{grouping}_{tol:g}ppm_{run}" + ("" if fold is None else f"_f{fold}") + ".npz"


def _fold_units(udir, fp, scope, task, mats, F_in, cfg, probes, a, grouping, tol, shuffle, counter,
                timings) -> tuple[dict, list]:
    """All folds of one fit run, unit by unit. Real run (shuffle None): test scores
    per probe and fold, and the selections. Shuffle i: the run's null value per
    probe (mean of fold metrics)."""
    run = "real" if shuffle is None else f"s{shuffle}"
    y = cfg["y"] if shuffle is None else shuffle_within_groups(
        cfg["y"], cfg["spec"], np.random.default_rng([SHUFFLE_SEED, shuffle]))
    fold_scores = {p: [] for p in probes}
    fold_metrics = {p: [] for p in probes}
    sels = []
    for i, (tr, te) in enumerate(cfg["folds"]):
        def compute(tr=tr, te=te):
            sc, sel = run_fold(task, mats, F_in, cfg["tok"], y, tr, te, probes=probes, timings=timings)
            if shuffle is None:
                return {p: sc[p] for p in probes}, {"sel": sel}
            return {}, {"metric": {p: float(fold_metric(task, y[te], sc[p])) for p in probes}}
        arrays, meta = unit(udir / _unit_name(scope, a, grouping, tol, run, i), fp, compute, counter)
        for p in probes:
            if shuffle is None:
                fold_scores[p].append(arrays[p])
            else:
                fold_metrics[p].append(meta["metric"][p])
        sels.append(meta.get("sel"))
    if shuffle is None:
        return fold_scores, sels
    return {p: float(np.mean(v)) for p, v in fold_metrics.items()}, sels


def run_probes(root: Path, layers=None, log=print, max_rss_gb: float | None = None, pilot: bool = False,
               pilot_out: Path | None = None) -> dict:
    """The probe stage (or, with pilot=True, the timed pilot, written to
    pilot_out or analysis/v1_8/pilot.json). See the module docstring.
    Resumable: see "Resumable units" above."""
    import schema
    import train
    t_start = time.perf_counter()
    code_at_start = code_state()
    layers = LAYERS if layers is None else tuple(layers)
    root = Path(root)
    od = out_dir(root)
    labels_by_tol = {tol: load_labels(root, tol) for tol in TOLERANCES_PPM}
    base = labels_by_tol[PRIMARY_TOL]
    for tol, df in labels_by_tol.items():
        if not (np.array_equal(df["chunk"].to_numpy(), base["chunk"].to_numpy())
                and np.array_equal(df["row"].to_numpy(), base["row"].to_numpy())):
            raise RuntimeError(f"labels at {tol} ppm are not on the same tokens as at {PRIMARY_TOL} ppm")
    F_in = input_features(base)
    timings: dict = defaultdict(float)

    if pilot:
        return _pilot(root, base, labels_by_tol, F_in, log, max_rss_gb, t_start, pilot_out, code_at_start)

    t0 = time.perf_counter()
    cfgs = prepare_configs(labels_by_tol)
    mults = {key: fold_multiplicities(c["spectra_per_fold"]) for key, c in cfgs.items()}
    timings["prepare"] = time.perf_counter() - t0
    udir = od / UNITS_SUBDIR
    fp_parts = run_fingerprint_parts(root)
    fp_input = _fingerprint(fp_parts)
    counter = {"computed": 0, "loaded": 0}
    results_rows: list[dict] = []
    boot_store: dict = {}
    selected_rows: list[dict] = []
    fit_info: list[dict] = []

    # input-only: once per (attribute, config); its scores and nulls are reused for every layer
    input_scores, input_null = {}, {}
    for (a, grouping, tol), cfg in cfgs.items():
        task = TASK[a]
        fs, _ = _fold_units(udir, fp_input, "input", task, None, F_in, cfg, ("input_only",), a, grouping, tol,
                            None, counter, timings)
        input_scores[(a, grouping, tol)] = fs["input_only"]
        if (grouping, tol) == PRIMARY_CONFIG:
            input_null[a] = [_fold_units(udir, fp_input, "input", task, None, F_in, cfg, ("input_only",), a,
                                         grouping, tol, i, counter, timings)[0]["input_only"]
                             for i in range(N_SHUFFLES)]
    log(f"input-only done ({time.perf_counter() - t_start:.0f} s; units computed {counter['computed']}, "
        f"loaded {counter['loaded']})")

    layer_probes = tuple(p for p in PROBES if p != "input_only")
    for L in layers:
        ckpt = root / "sae" / f"layer_{L}" / "seed_0" / "checkpoint.pt"
        fp_parts[f"sae_L{L}"] = sha256_16(ckpt)
        fp_layer = _fingerprint(fp_parts | {"layer": L})
        agg_paths = {key: udir / _unit_name(f"L{L}", key[0], key[1], key[2], "agg") for key in cfgs}
        done = {key: load_unit(path, fp_layer) for key, path in agg_paths.items()}
        mats = None
        if any(v is None for v in done.values()):
            t0 = time.perf_counter()
            sae = train.load_sae_from_checkpoint(ckpt, device="cpu")
            bits, feats = stream_layer(root, L, sae, base, log=log, max_rss_gb=max_rss_gb)
            mats = LayerMatrices(bits, feats)
            del sae, bits, feats
            timings[f"encode_L{L}"] = time.perf_counter() - t0
            log(f"L{L}: encoded {mats.bits.shape[0]} tokens, SAE nnz {mats.feats.nnz} "
                f"({timings[f'encode_L{L}']:.0f} s)")
        dctx = _dictionary_context(root, L)
        for (a, grouping, tol), cfg in cfgs.items():
            key = (a, grouping, tol)
            t1 = time.perf_counter()
            task = TASK[a]

            def compute_agg(a=a, grouping=grouping, tol=tol, cfg=cfg, key=key, task=task):
                fs, sels = _fold_units(udir, fp_layer, f"L{L}", task, mats, None, cfg, layer_probes, a, grouping,
                                       tol, None, counter, timings)
                fs["input_only"] = input_scores[key]
                null_vals: dict[str, list] = {}
                if (grouping, tol) == PRIMARY_CONFIG:
                    null_vals = {p: [] for p in layer_probes}
                    for i in range(N_SHUFFLES):
                        nv, _ = _fold_units(udir, fp_layer, f"L{L}", task, mats, None, cfg, layer_probes, a,
                                            grouping, tol, i, counter, timings)
                        for p in layer_probes:
                            null_vals[p].append(nv[p])
                    null_vals["input_only"] = input_null[a]
                tb = time.perf_counter()
                rows, boots = [], {}
                probe_layer_rows(L, a, (grouping, tol), task, cfg, fs, mults[key], null_vals, rows, boots)
                timings["bootstrap"] += time.perf_counter() - tb
                sel_rows, fits = [], []
                for fi, sel in enumerate(sels):
                    for basis in ("sae", "raw"):
                        for rank, (f, sc, d) in enumerate(sel.get(basis, []), start=1):
                            ctx = dctx.get(f, {}) if basis == "sae" else {}
                            sel_rows.append({
                                "attribute": a, "layer": L, "grouping": grouping, "tol_ppm": tol, "fold": fi,
                                "basis": basis, "rank": rank, "feature": f, "train_score": sc, "direction": d,
                                "concept_1": ctx.get("concept_1"), "f1_dom_1": ctx.get("f1_dom_1"),
                                "reliable_concept_1": ctx.get("reliable_concept_1"),
                                "reliable_f1_dom_1": ctx.get("reliable_f1_dom_1"),
                                "description": ctx.get("description")})
                    if "raw_dense_fit" in sel:
                        fits.append({"attribute": a, "layer": L, "grouping": grouping, "tol_ppm": tol,
                                     "fold": fi, **sel["raw_dense_fit"]})
                return ({k[-1]: v for k, v in boots.items()},
                        {"results": rows, "selected": sel_rows, "fits": fits})

            if done[key] is None:
                arrays, meta = unit(agg_paths[key], fp_layer, compute_agg, counter)
            else:
                arrays, meta = done[key]
                counter["loaded"] += 1
            results_rows.extend(meta["results"])
            selected_rows.extend(meta["selected"])
            fit_info.extend(meta["fits"])
            for p, v in arrays.items():
                boot_store[(a, L, grouping, tol, p)] = v
            mem = ""
            if max_rss_gb is not None:
                import build_dictionary
                mem = "; " + build_dictionary.memory_check(max_rss_gb)
            log(f"L{L} {a} {grouping} {tol:g} ppm: {time.perf_counter() - t1:.0f} s{mem}")
        mats = None                                  # free the layer before encoding the next

    leg = legibility_rows(results_rows, boot_store, tuple(layers))
    _write_csv_atomic(od / "probe_results.csv", results_rows)
    _write_csv_atomic(od / "legibility.csv", leg)
    _write_csv_atomic(od / "selected_features.csv", selected_rows)
    code_at_end = code_state()
    summary = {
        "schema_version": schema.PROBE_RESULTS_SCHEMA_VERSION,
        "code": {"start": code_at_start, "end": code_at_end, "changed_during_run": code_at_start != code_at_end},
        "settings": {"configs": [list(c) for c in CONFIGS], "primary": list(PRIMARY_CONFIG), "k": K_SPARSE,
                     "folds": f"StratifiedGroupKFold({N_FOLDS}, shuffle=True, random_state={FOLD_SEED})",
                     "n_boot": N_BOOT, "boot_seed": BOOT_SEED, "n_shuffles": N_SHUFFLES,
                     "shuffle": f"within spectrum, default_rng([{SHUFFLE_SEED}, i])", "delta": DELTA,
                     "logreg": f"L2, C={LOGREG_C}, lbfgs, max_iter={LOGREG_MAX_ITER}", "ridge_alpha": RIDGE_ALPHA,
                     "input_features": list(INPUT_FEATURES), "layers": list(layers)},
        "inputs_sha256_16": fp_parts,
        "units": dict(counter) | {"dir": f"{'/'.join(OUT_SUBDIR)}/{UNITS_SUBDIR}"},
        "raw_dense_fits": fit_info,
        "n_raw_dense_not_converged": sum(1 for f in fit_info if f.get("converged") is False),
        "timings_s": dict(timings) | {"total": time.perf_counter() - t_start},
        "caveats": list(CAVEATS),
    }
    if max_rss_gb is not None:
        import build_dictionary
        summary["memory"] = build_dictionary.memory_check(None)
    _atomic_write_text(od / "summary.json", json.dumps(summary, indent=1, default=float))
    return summary


def _pilot(root, base, labels_by_tol, F_in, log, max_rss_gb, t_start, pilot_out=None, code=None) -> dict:
    """Layer 2, is_by, primary config, fold 0: every probe once, plus the
    bootstrap of one probe on that fold; extrapolated to the full run."""
    import train
    timings: dict = defaultdict(float)
    t0 = time.perf_counter()
    cfgs = prepare_configs(labels_by_tol)
    timings["prepare"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sae = train.load_sae_from_checkpoint(root / "sae" / "layer_2" / "seed_0" / "checkpoint.pt", device="cpu")
    bits, feats = stream_layer(root, 2, sae, base, log=log, max_rss_gb=max_rss_gb)
    mats = LayerMatrices(bits, feats)
    timings["encode_one_layer"] = time.perf_counter() - t0
    cfg = cfgs[("is_by", "spectrum", PRIMARY_TOL)]
    fold_t: dict = defaultdict(float)
    t0 = time.perf_counter()
    fs, sels = _run_config("binary", mats, F_in, cfg, PROBES, timings=fold_t, folds_subset=[0])
    fold_wall = time.perf_counter() - t0
    _tr, te = cfg["folds"][0]
    M = fold_multiplicities([cfg["spectra_per_fold"][0]])
    t0 = time.perf_counter()
    bootstrap_metric("binary", [fs["raw_dense"][0]], [cfg["y"][te]], [cfg["tok_spec"][0]], M)
    boot_one = time.perf_counter() - t0
    mem = __import__("build_dictionary").memory_check(None)

    n_isby = len(cfg["y"])
    per_fold_layer = fold_wall - fold_t["fit_input_only"]
    per_fold_input = fold_t["fit_input_only"]
    runs_per_attr = N_FOLDS * (1 + N_SHUFFLES) + N_FOLDS * (len(CONFIGS) - 1)   # fold-runs per layer
    est_layer_fits, est_input, est_boot = 0.0, 0.0, 0.0
    sizes = {}
    for a in ATTRIBUTES:
        frac = len(cfgs[(a, "spectrum", PRIMARY_TOL)]["y"]) / n_isby
        sizes[a] = len(cfgs[(a, "spectrum", PRIMARY_TOL)]["y"])
        est_layer_fits += runs_per_attr * per_fold_layer * frac
        est_input += runs_per_attr * per_fold_input * frac
        est_boot += len(CONFIGS) * len(PROBES) * N_FOLDS * boot_one * frac * (3 if TASK[a] == "ordinal" else 1)
    est_total = len(LAYERS) * (timings["encode_one_layer"] + est_layer_fits + est_boot) + est_input + timings["prepare"]
    out = {
        "measured_s": {"prepare": timings["prepare"], "encode_layer_2": timings["encode_one_layer"],
                       **{f"fold0_{k}": v for k, v in fold_t.items()}, "fold0_wall_all_probes": fold_wall,
                       "bootstrap_one_probe_fold": boot_one,
                       "total": time.perf_counter() - t_start},
        "fold0_metrics": {p: fold_metric("binary", cfg["y"][te], s[0]) for p, s in fs.items()},
        "raw_dense_fit": sels[0].get("raw_dense_fit"),
        "population_sizes_20ppm_spectrum": sizes,
        "n_tokens": len(base), "sae_nnz": int(feats.nnz),
        "model": "per layer: encode + sum over attributes of (fold-runs x fold-0 cost x population / is_by "
                 "population) + bootstrap; input-only once; fold-runs per attribute and layer = "
                 f"{runs_per_attr} (5 x (1 + 10 shuffles) primary, 5 peptide, 5 at 10 ppm); linear in "
                 "population size (an approximation: lbfgs iterations vary); ordinal bootstrap taken as 3x",
        "estimate_s": {"per_layer_fits": est_layer_fits, "per_layer_bootstrap": est_boot,
                       "input_only": est_input, "total": est_total},
        "estimate_h": est_total / 3600, "memory": mem,
    }
    out["code"] = code
    _atomic_write_text(Path(pilot_out) if pilot_out is not None else out_dir(root) / "pilot.json",
                       json.dumps(out, indent=1, default=float))
    return out
