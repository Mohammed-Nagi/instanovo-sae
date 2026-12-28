# Sparse Autoencoders for De Novo Peptide Sequencing

Sparse autoencoders trained on the residual-stream activations of
[InstaNovo](https://github.com/instadeepai/InstaNovo)'s encoder at four depths (layers 2, 4, 6, 8).
Every spectral peak is compared with first-principles fragment-ion theory rather than a reference
database, and the minority that match a theoretical fragment are labelled with its chemistry, so we
can ask which learned features correspond to which chemical events, correlationally and causally,
and what the model attends to that the theory cannot label.

This repository holds the research pipeline and the start of an inspection tool built on it
(`src/inspector/`). The model checkpoint and the nine-species benchmark behind the results below are
public. Current state and open work: `STATUS.md`. Full history, including every known problem:
`RECORD.md`.

## Results in this repository

| Path | Contents |
|---|---|
| `paper_artifacts/eval_reports/layer_{2,4,6,8}.json` | Every evaluation phase per layer, including causal ablation |
| `paper_artifacts/feature_descriptions/layer_{2,4,6,8}.csv` | LLM feature descriptions with held-out prediction scores. **Written with annotation labels and the true peptide in the prompt**; see the correction in that folder's README |

Headline numbers, all from the runs these files record:

- **Reconstruction.** FVE 0.985 / 0.970 / 0.944 / 0.920 at layers 2 / 4 / 6 / 8, with over
  99.5% of sequencing loss preserved when the reconstruction is substituted into the forward pass.
  The loss was computed against the unmodified peptide sequence, which is the wrong target for
  modified spectra (10% of the evaluation spectra available locally).
- **Most peaks are unlabelled.** The annotator matches 38% of peaks to a theoretical fragment. That
  share includes chance matches and two labelling bugs (`RECORD.md`, Finding 9), which also affect
  every concept-level number in the reports.
- **Association is not use.** Spearman correlation, across concepts, between a concept's best
  `F1dom` among its single-ablated detectors and the selectivity of its group ablation is
  +0.23 / -0.15 / -0.05 / +0.17 across the four depths (n = 35 concepts per layer, 15 dropped for
  undefined selectivity; p >= 0.18 at every depth; `python -m analysis` reproduces it).

## Layout

| File | Role |
|---|---|
| `run_pipeline.sh` | Orchestration: resume, artefact reuse, publishing |
| `src/instanovo_io.py` | The single boundary against the InstaNovo API |
| `src/extract.py` | Multi-layer activation extraction, one forward pass |
| `src/annotate.py` | Per-peak fragment-ion annotation: 50 concepts, 14 families |
| `src/train.py` | SAE: BatchTopK training, AuxK recovery, JumpReLU inference |
| `src/evaluate.py` | Eight-phase evaluation suite |
| `src/interpret.py` | LLM feature description, scored by held-out activation prediction |
| `src/schema.py` | On-disk schema versions shared across the pipeline |
| `src/analysis.py` | Post-hoc analyses: hub features, description blinding, label audit, activation screen |
| `src/build_dictionary.py` | The feature dictionary: one parquet per layer, plus feature examples |
| `src/probe.py` | Probes for b/y fragment structure, run through `python -m analysis` |
| `src/inspector/` | The inspection tool: runtime and dictionary loader |
| `src/detached.py` | Runs a long command in the background and logs its exit code |
| `tests/` | pytest suite |
| `STATUS.md`, `RECORD.md`, `CLAUDE.md` | Current state, full history, working rules |

The pipeline has four sequential stages — extract, annotate, train, evaluate — plus `interpret.py`
afterwards. The analyses, the dictionary and the inspector read what it wrote.
Every step is idempotent and skips when its output exists, so the pipeline is safe to interrupt
(but see the known problem under **Running**).
Extraction and annotation are the expensive one-off stages and are reused across every layer,
seed and SAE width.

Each stage records a schema version in what it writes and each consumer rejects an unexpected
one, which turns a stale-artefact mistake into an error rather than silently wrong numbers.

InstaNovo is a PyPI dependency, not vendored. Only eight upstream symbols are used, all through
`instanovo_io.py`.

## Setup

Python 3.10–3.13 (`instanovo` pins `<3.14`).

```bash
uv python install 3.13
uv sync --extra cu126          # GPU; --extra cpu for CPU-only
PYTHONPATH=src uv run python -c "import instanovo_io, extract, annotate, train, evaluate; print('imports OK')"
```

`MODEL_PATH` takes a local `.ckpt` or a pretrained id that InstaNovo resolves and caches
(`instanovo-v1.1.0` is what we used). It defaults to `checkpoints/instanovo_v1.1.0.ckpt`, which the
inspector also reads. Copy `.env.example` to `.env`, both at the repo root, for `OPENAI_API_KEY`, needed
only by `interpret.py`. `.env` is gitignored and must never be committed.

## Running

`run_pipeline.sh` is bash; on Windows use Git Bash or WSL.

**Known problem.** The script still looks for `schema.py` in the repo root, but it is now in `src/`.
Until that is fixed, resuming over an existing annotation and the smoke run's final check are
expected to fail with `No module named 'schema'`. Setting `PYTHONPATH=src` on the call should avoid
it, but this is untested. The interpretation step (`RUN_INTERPRET=1`) fails because it does not pass
the required `--run-tag`; call `interpret.py` directly, as below.

```bash
SMOKE_TEST=1 MODEL_PATH=instanovo-v1.1.0 ./run_pipeline.sh   # end to end, a few thousand spectra
MODEL_PATH=instanovo-v1.1.0 ./run_pipeline.sh                # full nine-species run
```

The smoke run writes to its own `OUTPUT_ROOT` and ends with a verification block that fails
non-zero if any layer's schema, decoder norms, FVE, `L0` or threshold look wrong.

Frequently used overrides:

```bash
LAYERS_OVERRIDE="8"        # one layer; layers are independent once extraction is done
SKIP_TRAIN=1               # evaluate existing checkpoints, never train
OUTPUT_ROOT=/mnt/ssd/sae   # where artefacts land
KEEP_CHUNKS=0              # delete activations afterwards (KEEP_CHUNK_SAMPLE retains N/layer)
FORCE_EXTRACT=1            # re-extract even if the manifest looks complete
RUN_PHASE_8=1              # causal ablation (off by default; see below)
RUN_INTERPRET=1            # LLM description pass; currently fails, see above
DEVICE=cpu                 # override the auto-detected device
```

`DEVICE` follows the hardware by default and is strict when set explicitly, so `DEVICE=cuda` on a
machine without a usable GPU aborts rather than silently running orders of magnitude slower.

### Evaluation phases

Phases 1–6 run from cached chunks alone; 7 and 8 need `MODEL_PATH`, and the model is imported
lazily so the rest work without it. Phase *numbers* are a stable cross-file contract keying
`report.json`, the `--skip` CLI and the Phase 4 resume cache, so they stay fixed even though
execution order differs: Phases 3 and 4 run as one streaming pass, and Phase 8 and the
cross-layer checks consume Phase 4's output.

**Phase 8 (causal ablation) is off by default.** Its cost is
`n_concepts × (1 + controls + ABLATION_PER_FEATURE_TOP)` model passes over `ABLATION_SPECTRA`
spectra per layer, which dominates the runtime. Run it alone against a finished output root:

```bash
PHASE8_RESUME=1 SKIP_TRAIN=1 ABLATION_PER_FEATURE_TOP=5 \
LAYERS_OVERRIDE="2" OUTPUT_ROOT=... ./run_pipeline.sh
```

`ABLATION_PER_FEATURE_TOP` is the dominant term. Targets are ranked by `F1dom`, so rank 1 is
always the concept's strongest detector; the reported results use 5. Progress is checkpointed per
concept to `eval/phase8_partial.json` and resumes to exactly what an uninterrupted run would
produce, since each concept's random draws are keyed on its own index.

### LLM-assisted interpretation

`interpret.py` adapts the description pipeline of InterPLM (Simon and Zou, 2025). It reads a
finished evaluation directory and needs `OPENAI_API_KEY`.

```bash
python src/interpret.py \
  --eval-dir       $OUTPUT_ROOT/sae/layer_2/seed_0/eval \
  --extract-dir    $OUTPUT_ROOT/extract \
  --annotation-dir $OUTPUT_ROOT/annotation \
  --sae-checkpoint $OUTPUT_ROOT/sae/layer_2/seed_0/checkpoint.pt \
  --output-dir     $OUTPUT_ROOT/interpret/layer_2 \
  --target-layer   2 \
  --run-tag        blind_v1 --blind
```

Each run writes to `<output-dir>/<run-tag>/` and records its settings in `run_config.json`; a
resume with different settings fails. `--dry-run` builds the prompts, prints one of each and a
cost estimate, and calls and writes nothing. `--chunk-indices` pins the chunks to encode (all must
be on disk). Features are assigned to exactly one stratum, in precedence order: `causal` (needs
Phase 8), `unexplained` (the discovery set: activation mass on peaks the theory cannot label),
`concept` (positive control), `unlabelled`.

`--blind` withholds the annotator's matched-ion label, the neighbour-peak labels and the true
peptide from both the description and the prediction prompt, keeping only what the model receives
(peak m/z and intensity, neighbours as m/z@intensity, precursor, the latent-summary-token marker).
Without it those columns are shown, as they were behind the released descriptions
(`paper_artifacts/feature_descriptions/`), which were therefore written with annotation labels and
the true peptide in the prompt and are not inferred from spectra alone. Concept labels are shown
only with `--include-concept-labels`, which `--blind` refuses.

Each description is scored by showing held-out examples without activations, asking the model to
predict each, and correlating against measured values (Pearson r), plus detection AUROC (firing vs
non-firing held-out tokens) from the same predictions. Examples are split by spectrum, with random
example ids and row order, all drawn from an RNG keyed on (seed, layer, feature). As a baseline,
each feature's held-out set is also predicted from `--n-shuffles` (default 3) other features'
descriptions; `description_beats_baseline` is r above the 95th percentile of those shuffled r in
the layer. Results append to resume logs as they complete, so an interrupted run does not pay
twice.

Expect `unlabelled` to come back empty. With 12,288 features against 50 concepts, everything that
fires appreciably picks up some significant association, leaving that pool to the near-dead tail.
That is a property of the layer, not a misconfiguration.

## Inspector

`src/inspector/` explains what the encoder extracted from one spectrum: InstaNovo's prediction, the
SAE features active on each peak at layers 2, 4, 6 and 8, what the dictionary knows about them, and
how the log-probability of each predicted residue changes when a feature is removed by exact,
error-preserving ablation. It does not explain how the decoder chose each residue.

The SAEs explain **InstaNovo v1.1.0** and no other version. The inspector needs that checkpoint, the
SAE checkpoints and the feature dictionary, none of which is in this repository. The Python API is
`inspector.runtime` (`explain`, `Inspector`); the dashboard is not written yet.

## Scale

639,286 spectra, ~67.5M encoder tokens per layer. Extraction is ~104 GB per layer in bfloat16 and
is the largest one-off cost, so `KEEP_CHUNKS=1` is the default. SAE: `F = 12,288` (16× expansion
of `d_model = 768`), `k = 32`, 3 epochs. `N_PEAKS` (default 200) is recorded in the extract
manifest and read back by `evaluate.py`, so Phases 7–8 rebuild exactly the spectra extraction saw.

A manifest listing a chunk is not evidence the file exists — `KEEP_CHUNKS=0` prunes activations
and leaves the manifest intact — so anything selecting chunks stats the file first.

## Outputs

```
$OUTPUT_ROOT/
├── extract/      manifest.json, extract_config.json, chunks/
├── annotation/   annotation_manifest.json, concept_phi.pt, labels/
├── sae/layer_{L}/seed_{S}/
│   ├── checkpoint.pt, training_log.jsonl
│   └── eval/     report.json, per_feature_stats.csv,
│                 feature_label_associations.csv, top_activating_tokens.csv,
│                 causal_ablation.csv, cross_layer_matches.csv
├── interpret/layer_{L}/<run_tag>/   feature_descriptions.{csv,json}, run_config.json
├── interpret/layer_{L}/archive/     superseded runs, read by nothing
├── dictionary/   layer_{L}.parquet, examples/, fit_reference.{json,csv}
├── analysis/     outputs of analysis.py, probe.py and the inspector's audits
└── logs/
```

None of these is committed except the summaries listed under **Results** above; see `.gitignore`.

`Dockerfile.aichor` and `manifest.yaml` describe the cluster job used for the reported runs. The
PVC name in the manifest is a placeholder; substitute your own to use it.

## Citation

Paper in preparation.

Built on InstaNovo (Eloff et al., *Nature Machine Intelligence* 7:565–579, 2025), evaluated on the
nine-species benchmark (Wen and Noble, *Scientific Data* 11, 2024). The interpretation step follows
InterPLM (Simon and Zou, *Nature Methods* 22:2107–2117, 2025).

## License

Apache-2.0, matching upstream InstaNovo. See `LICENSE`.
