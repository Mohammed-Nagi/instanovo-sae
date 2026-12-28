# Status

The current state, in short. The full history (task specs, pre-registrations,
amendments, results, behaviour changes, findings, log) is in `RECORD.md`, under
the task ids and finding numbers used here.

At the end of every session: update this file, add a line to the Log at the end
of `RECORD.md`, and put new ideas in the backlog below. New results,
pre-registrations and findings go in `RECORD.md`; text already there is never
edited, only corrected by a dated note.

## Now

**Frozen (decided 2026-12-28).** This repo is the exploratory study on
InstaNovo v1.1.0. No new work starts here.

- New work moves to a separate repo targeting InstaNovo v1.3.0, once a
  compatibility check and a one-SAE pilot pass.
- The claims below are hypotheses to test there.
- If the pilot fails, the paper is written from this repo's results.
- The ladder partner-deletion test moves to the new repo.
- The inline-modification bug (candidate Finding 11) is fixed in the new repo.
  Its impact is not measured here.

Required only if the paper is based on this repo:
- [ ] Fix `run_pipeline.sh` (schema import, Step 6) and verify with a local
      smoke test. `schema.py` moved to `src/` in `5688682`, but lines 313, 770
      and 1271 still look for it in the repo root, so a run over an existing
      annotation should abort and the smoke test's final check should fail (the
      import error was reproduced on its own; the pipeline was not run).
      `PYTHONPATH=src` on the call should work around it. Step 6: see the
      backlog, Pipeline.

## Paper claims (provisional)

1. **The encoder represents ion series, charge and b/y identity beyond what the
   peak's own input gives.** Within spectra, raw activations beat the
   input-only probe in all 12 cells, each with the 95% CI lower bound above
   0.02 AUROC. (V1-8, Amendments 1 and 2)
2. **Sixteen SAE features expose this no better overall than 16 raw neurons.**
   Within spectra, SAE-16 minus raw-16 lies between −0.029 and +0.017 AUROC over
   the same 12 cells. Its 95% CI is above zero in 2 cells (series L4, L6),
   below zero in 7 and includes zero in 3. (V1-8, results and Amendments 1
   and 2)
3. **Concept labels from spectrum annotation contain many chance matches, and
   only 8 of 50 pass our reliability rule.** (Findings 9 and 10, V1-3b)
4. **Activation is a useful but incomplete screen for causal effect.** The top
   8 features by activation include on average 84–90% of a peak's 3 largest
   single-feature effects, against 25–28% by chance. (V1-5, screen (b))

State with them:
- Claims 1, 2 and 4: one dataset (nine-species), one SAE seed, and every
  spectrum used was SAE training data (Finding 7).
- Claims 1 and 2: the input-only probe sees the peak's m/z, intensity and
  intensity rank, the number of peaks, and the precursor's m/z, charge and mass,
  but no other peak. Decodable does not mean used by the decoder. The within-spectrum rule (Amendment 2) is
  post hoc. The b/y labels keep chance matches: about 10% of b/y and 21% of 2+
  labels.
- Claim 3: measured on 200 local spectra. The rule needs a chance fraction of at
  most 0.2, no positives added by a labelling bug, and dependence on the
  peptide. Of the 50 concepts, 18 could never pass: the rule does not count them
  as peptide-dependent, and 13 of those are not derived from annotation labels at
  all. Of the other 32, 21 exceed the chance limit, 3 more fail only on a bug, 8 pass.
- Claim 4: 16 spectra from two chunks. Effects are absolute changes in the log
  probability of InstaNovo's prediction, from exact, local, single-feature
  ablations. Peaks with 8 or fewer active features and the latent token are
  excluded.

Not claims:
- **Ladder: unresolved.** L2 is dropped. L4–L8 pass the registered rule, but
  fragment charge and chance matches could explain some or all of the gain.
  (V1-8, "Status of the ladder claim")
- **Attribution patching:** can't be reproduced from the repo, so the paper
  cites no numbers from it. (V1.1-1)
- **Fragment index:** excluded; the input alone already gives it. (V1-8)
- **Concept-level results** (F1dom analyses, depth ordering, Phase 8 concept
  groups): not claims until the label rebuild. (Findings 2, 3, 9, 10)

## Tasks

v1 was to be done when a scientist could load a benchmark spectrum in
the dashboard, see InstaNovo's prediction, inspect the active features on any peak at any layer
with honest labels and evidence, and ablate a feature to see its effect on each
predicted residue. Specs and results for every task are in `RECORD.md`.

Nothing is open while the repo is frozen.

Deferred (2026-12-28):
- **V1-6** Dashboard, `src/inspector/app.py`
- **V1-2c** Layer 8 descriptions (~$3.84)
- **V1-7** README claims: stale and unsupported ones fixed 2026-12-28; the
  headline results and the dashboard section are not written
- **V1.1-1** Global importance
- **V1.1-2** Descriptions at scale
- **V1.1-3** Error-detection test (pre-specified)

Done:

| Task | Outcome |
|---|---|
| V1-1 Hub inventory | A few hub features dominate the group ablations; F1dom does not predict selectivity |
| V1-2a, V1-2b Blinded descriptions | Blinding leaves r unchanged overall (layers 2/4/6) |
| V1-3 Feature dictionary | One parquet per layer, the contract with the tool |
| V1-3b Concept reliability | 8 of 50 concepts meet the display rule |
| V1-4a Runtime forward pass | Matches the stored activations; 123/200 test peptides exact |
| V1-4b Exact ablation | 0.1–0.2 s per ablation, 1–6.5 s per peak |
| V1-4c Audit case study | H5 supported (a notation choice); H1, H2, H7 not supported; H3, H4, H6 undetermined |
| V1-5 Data for the tool | Demo set, feature examples, fit reference, activation screen |
| V1-8 Representational probing | No cell legible with 16 features (charge L6 undetermined); the encoder adds to the input for series, is_by and charge; ladder unresolved |

## Backlog (frozen with the repo; not a plan)

V1-8 code:
- `probe.code_state` sets `changed_during_run` by comparing git HEAD. It should compare file hashes instead (`src/probe.py` and the other modules the run imports), so that a docs-only commit during a run does not set it.
- `build_dictionary.memory_check` reads the working set at step boundaries. On Windows the working set is trimmed under pressure, so the check misses peaks (V1-8: it read 0.51 GB right after an 8.10 GB peak). Guard on peak or private bytes, or check inside long steps.
- The memory-heavy step is is_by in the primary config: 264k tokens, 10 shuffle nulls, peak 9.24 GB. Find what holds the memory (fold copies, standardised training copies, or bootstrap arrays) before the next probe run on this machine.
- A resumed probe run writes `summary.json` once, at the end, so its units counts, timings and code record cover only the final segment. Keep a per-segment record (start, end, code, counts) appended under `analysis/v1_8/`.
- V1-8 ladder, same-charge pairs (**not approved**, 2026-12-28): repeat the within-spectrum ladder metric with pairs that share series and charge (see "Open confound" in the Amendment 2 results, `RECORD.md`). Would need an amendment before computing. It controls for charge, not for chance matches.
- V1-8 ladder, partner deletion (candidate test, **not approved** here, 2026-12-28; moves to the new repo): delete a peak's ladder partners, rerun the encoder, and compare the drop in its ladder probe score with the drop from deleting the same number of non-partner ladder members of the same series, charge and similar intensity. It tests whether the score depends on the partners themselves, which neither the charge nor the chance-match confound predicts.
- V1-8 follow-ups, out of scope there: group-level causal interventions on the SAE-16 sets selected for ladder, series and charge; linking these attributes to decoder choices; the same probes on data the SAEs were not trained on (an SAE validation chunk, another dataset).

Data:
- Candidate Finding 11 (inline modifications in stored `peptides`, 3.9% of the corpus, chunks 515–624). **Decided 2026-12-28: fixed in the new repo, not measured here.** The earlier plan was to measure the impact by re-annotating the affected local spectra (chunks 520/572) with the bare sequence and diffing the stored labels; then decide on a fix (bare sequence in `extract._read_dataset_row`, or a guard in `annotate`) and whether the stored annotation, label audit, dictionary examples and descriptions need regenerating.

High priority after V1-6:
- Pre-registered peak-shift test for H7 (row 43804): shift the true-only y10–y15 peaks by ±0.036 Da (towards an exact Q match / further away), recompute M with no SAE involvement, to test whether InstaNovo resolves the ~20 ppm K/Q difference. Fix the shifts, peaks and prediction before running. (From the V1-4c exploratory sweep: the y peaks lie 0–6 ppm from K and 18–28 ppm from Q.)

Tool:
- Warm up beam search at Inspector load: the first call costs ~12 s extra (V1-4a)
- Re-decode under ablation (beam search with the ablation hook, ~2–4 s): V1-4b reports Δ log p of the original residues and teacher-forced argmax flips, not a new prediction
- Faster per-peak clicks on large spectra (4–6.5 s at ~150 peaks, V1-4b): rerun only from layer L onward with the layer input cached, or a compact summary encoding for the JSON size
- Precomputed demo-set ablations (V1-5 computes demo ablations live in the dashboard; precompute only for a static public demo)
- Exhaustive ablation against the true target (V1-5 uses the prediction only)
- Corpus-maximum reference for feature-example activations (Phase 3 `top_activating_tokens.csv`, 625 chunks) beside the local top 20
- Quantile-sampled feature examples (not only the top 20), and examples for all features (V1-5: demo-set features only)
- Corpus builder: run InstaNovo + the SAEs on an arbitrary spectra file (mgf/mzML/parquet) to produce feature examples, so the dictionary can be rebuilt on other datasets without the extraction pipeline

Pipeline:
- `run_pipeline.sh` Step 6 does not pass `--run-tag`, which is now required, so it fails loudly. Add `INTERPRET_RUN_TAG`, `INTERPRET_BLIND`, `INTERPRET_CHUNK_INDICES` and `INTERPRET_N_SHUFFLES`. The publish pattern `interpret/layer_*/*` already matches run-tag subdirectories (fnmatch `*` crosses `/`). Also fix the success log line (`run_pipeline.sh:1494`), which still prints the pre-run-tag path `$INTERPRET_OUT/feature_descriptions.csv`.
- Residue-to-peak attribution (gradient × input / integrated gradients, peak deletion)
- Failure diagnostics: features that predict wrong residues; I/L, deamidation, K/Q cases
- Four-way cross-layer matching on the 12 shared local chunks
- `extract._to_proforma` writes N-terminal mods without ProForma's hyphen, which spectrum_utils rejects, so such spectra are annotated all-noise (Finding 6). 0 of the 13,312 local spectra are affected; count over the full corpus and fix with a schema bump if any are

Rigour (CPU):
- Hub inventory only sees the top-5 F1dom detectors per concept (121–162 features per layer); a hub outside those lists is invisible until the per-feature scan (cluster)
- Per-(concept, feature) pair correlation of F1dom vs selectivity (n=175 per layer; gives +0.19/−0.02/+0.08/+0.03) as a complement to the concept-level one
- Context dependence per feature (peak's own m/z + intensity vs neighbours)
- Linear-probe baseline per concept (V1-8 did this for b/y attributes, not for concepts)
- Decision-tree baseline for descriptions
- Revisit the description evaluation protocol before any publication (known limits: small example sets, single draw, random negatives).
- Hard negatives for description scoring: held-out zeros are random tokens, so r and AUROC partly measure active-vs-easy-zero separation; add near-miss negatives (e.g. similar m/z or co-firing features) so unexplained vs concept is not confounded with ease of prediction (V1-2b note c)
- Per-feature shuffled null (more shuffles per feature) instead of the per-layer pooled p95 (V1-2b note b)
- Peptide-level describe/held-out split: the V1-2 split is by spectrum, and the same peptide can still appear on both sides in different spectra; precursor m/z gives it away even blind
- Depth ordering with an F1dom-weighted peak layer and tie margins
- Check which residue pairs InstaNovo's mass metric merges (< 0.1 Da apart in
  its residue set, beyond the notation-equivalent N[UNIMOD:7]/D and
  Q[UNIMOD:7]/E), computed from the residue masses; Q/K (0.036 Da) is one
  (Finding 8(b))

Rigour (cluster/GPU):
- Phase 8 rerun: error-preserving ablation, per-feature scan, ~50 controls, bootstrap CIs
- Phase 7/8 rerun with `modified_sequence` targets (Finding 5): report how much the layer-level CE, loss recovered and per-feature ΔCE move; then drop the caveat from the dictionary's `causal_provenance` (`build_dictionary.PHASE8_TARGET_CAVEAT`)
- Random-init InstaNovo control
- Seed stability (2–3 more seeds per layer)
- Full label rebuild (Findings 9 and 10; V1-3b only documents the current
  labels), recomputed on the original 625-chunk data: annotation → Phase 4 →
  dictionary → V1-2 strata → concept reliability table. Fixes and decisions:
  restrict immonium ions to residues in the peptide (spectrum_utils generates
  all 23), and decide on immonium ions of modified residues; make `IonGeometry`
  treat spectrum_utils' internal end as exclusive; neutral losses on b/y only;
  decide whether internal fragments are labelled at all (chance fraction 0.54;
  NH3 losses on internal 0.92); ¹³C isotope peaks (excess 8% of noise above
  m/z 1,000); 2+ fragments (charges are capped at z − 1, the spectrum_utils
  default, not passed explicitly, so charge-2 precursors get none); a ions
  (excess 2.8% of noise). Rerun the label audit on the new labels.
- Decoy null for F1dom: per concept, the F1dom each feature reaches against the
  same concept computed from decoy-peptide labels (same-composition decoys as
  in the label audit), so an association can be compared with what chance
  matches alone produce
- Check InstaNovo v1.1 training data vs the nine-species benchmark
- If the SAEs are retrained, exclude the test split (chunks ≥ 515) (Finding 7)
- InstaNovo v1.2.0 (instanovo-v1.2.0.ckpt) is now the default release model; the SAEs explain v1.1.0. At the next retraining, decide whether to retrain on v1.2.0 (check its preprocessing, since 1.2.x predict passes use_spectrum_utils=False), excluding the test split (Finding 7). The tool and dashboard must state the model version.

Paper: before any publication, revisit every concept-level result: the F1dom
analyses (Finding 3 correlations, depth ordering, Phase 4 tables), the V1-2 concept stratum (mostly m/z detectors,
Finding 9) and the Phase 8 concept groups. They rest on labels with two bugs and
chance-dominated classes (Findings 9 and 10), and need the label rebuild and the
F1dom decoy null above.
