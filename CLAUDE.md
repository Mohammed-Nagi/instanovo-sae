# instanovo-sae

Sparse autoencoders on InstaNovo's encoder (layers 2, 4, 6, 8), a first-principles
fragment-ion annotator, an evaluation suite, and LLM feature descriptions.

## Goal

An **interpretability tool used alongside InstaNovo**: a Python API plus a
dashboard that lets scientists using InstaNovo inspect a spectrum as the model
processes it — which SAE features fire on each peak at each layer, what they
mean, how well that meaning is validated, and how the log-probability of each
predicted residue (or of a given target peptide) changes when a feature is
removed by exact, error-preserving ablation. Scope is the encoder; the tool explains what the
encoder extracted, not how the decoder chose each residue, and the UI says so.

**This repo is now frozen as the exploratory study on InstaNovo v1.1.0**
(decided 2026-12-28): no new experiments or features here.
The runtime and the dictionary exist; the dashboard is deferred. New work moves
to a separate repo targeting InstaNovo v1.3.0, once a compatibility check and a
one-SAE pilot pass. The claims in `STATUS.md` are hypotheses to test there; if
the pilot fails, the paper is written from this repo's results.

- `STATUS.md` holds the current state: the freeze, provisional paper claims,
  deferred tasks and the backlog. Read it at the start of every session and
  update it at the end.
- `RECORD.md` holds the full history: task specs, pre-registrations, amendments,
  results, findings and the log. Read it only when you need the history. Never
  edit its text: correct it with a dated note, and add a line to its Log at the
  end of every session.

## Repo layout

```
src/                       one source root (run with PYTHONPATH=src)
├── instanovo_io.py        the only boundary against the InstaNovo API
├── extract.py, annotate.py, train.py, evaluate.py, interpret.py   research pipeline
├── schema.py              on-disk schema versions
├── analysis.py            post-hoc analyses: hubs, descriptions, label audit, demo set,
│                          activation screen; CLI for probe.py
├── build_dictionary.py    builds the feature dictionary and its examples
├── probe.py               V1-8 representational probing (labels, probes, outcomes)
├── detached.py            runs a long command without a console window, logs exit code
└── inspector/             the tool
    ├── runtime.py         explain(spectrum) (V1-4a), exact ablation (V1-4b), and the
    │                      V1-4c audit and V1-5 screen commands
    ├── dictionary.py      loads the feature dictionary; per-feature summaries
    └── app.py             dashboard (V1-6, deferred, not written)
tests/                     pytest
paper_artifacts/           released report.json per layer, description CSVs (unblinded,
                           Finding 1) (read-only)
run_pipeline.sh            pipeline orchestration
STATUS.md                  current state: freeze, claims, deferred tasks, backlog
RECORD.md                  full history: specs, results, findings, log
docs/                      paper material (gitignored, local only)
```

## Local data (gitignored)

One combined root, `sae_pipeline_outputs/`; InstaNovo checkpoint at
`checkpoints/instanovo_v1.1.0.ckpt`.

```
sae_pipeline_outputs/
├── combined_ninespecies.parquet   the pipeline's input, 639,286 merged spectra (1.17 GB)
├── extract/       manifest.json is a consolidated 13-chunk manifest (n_chunks=13,
│                  the chunks on disk, 8.2 GB); the annotation manifest lists 625.
│                  ChunkStream joins a consolidated manifest by chunk id.
│                  meta, acts_L2, acts_L4: 13 chunks; acts_L6, acts_L8: 12.
│                  manifest_run{1,3,4}.json: the original per-run manifests
├── annotation/    labels/ for the same 13 chunks
├── sae/layer_{2,4,6,8}/seed_0/
│   ├── checkpoint.pt
│   └── eval/      report.json, per_feature_stats.csv, ...
│                  causal_ablation.csv only L2/L4 (numbers also in report.json)
├── interpret/layer_{L}/<run_tag>/    descriptions: blind_v1 (dictionary), unblinded_v2
│                                      (comparison only); L8 runs incomplete
├── interpret/layer_{L}/archive/      superseded runs (unblinded_v1), provenance only;
│                                      nothing reads it (schema.check_run_tag)
├── interpret/_superseded_head_sample/ earlier descriptions, not used; nothing reads it
├── analysis/                          outputs of analysis.py and inspector.runtime
│   ├── *.csv, *.json                  hubs, f1dom_selectivity, description_blinding,
│   │                                  description_shuffled_null, reliable_associations
│   ├── label_audit/                   Findings 8(d) and 9; concept_reliability.csv
│   ├── v1_4c/                         audit case study: candidates, hypotheses, part B
│   ├── v1_5/                          demo set, explanations, screen sample,
│   │                                  screen/ablation/row_{r}_L{L}.parquet, screen results
│   └── v1_8/                          probing: sample, labels_{20,10}ppm, chance, crosscheck,
│                                      probe_results, legibility, outcomes, within_spectrum,
│                                      index_fault_checks, selected_features,
│                                      summary; units/ (resumable run, ~200 MB); pilot_rerun/
├── logs/                              pipeline run logs (cited by Finding 7), V1-8 logs
└── dictionary/
    ├── layer_{L}.parquet              the contract between pipeline and tool
    ├── examples/                      layer_{L}.parquet (top-20 spectra per demo feature),
    │                                  spectra.parquet (context), fit_{L}.parquet
    └── fit_reference.{json,csv}       per-spectrum centred FVE quantiles per layer
```

Anything needing the full corpus (Phase 4, full Phase 8) waits for the cluster.

## Rules

- No new top-level directories, output roots or parallel versions of existing
  modules without asking. Edit modules in place; new behaviour goes behind a flag.
- Every generated file goes under `sae_pipeline_outputs/<stage>/`.
- Every number that reaches a report or the UI is computed by code in this repo.
- The tool depends on the pipeline only through checkpoints (SAEs read with
  `train.load_sae_from_checkpoint`), `instanovo_io`, `annotate`, `schema` and the
  dictionary — not through eval internals.
- Stay inside the current v1 task. Ideas for later go into the backlog in
  `STATUS.md`, not into code.
- Machine: 15.4 GB RAM (often a few GB free), 6 cores, no usable GPU. Load one
  chunk at a time; never materialise a full [n_tokens, 12288] matrix.
- Work on `main`, one commit per finished task. `docs/` is gitignored and stays
  local. `CLAUDE.md`, `STATUS.md` and `RECORD.md` are committed and the repo is
  public: never write keys, tokens, personal paths or private notes into them.
- Causal effects are reported as effect sizes with their provenance (exact
  ablation vs an estimate such as attribution patching; scope local / global /
  joint; the teacher-forced target; SAE-patched vs error-preserving; n spectra;
  CI if any) — no binary labels or thresholds without uncertainty. Features
  never measured are "untested", never "not important". The tool itself uses
  exact ablation only (V1-4b; AtP was unreliable, see V1.1-1), and a small
  single-feature effect means "removing this alone changes little".
- Keep the existing style: idempotent stages, schema versions, seeded RNGs,
  loud errors over silent fallbacks. Python 3.10–3.13, `uv`.
- Run tests with `PYTHONPATH=src uv run python -m pytest tests`
  (`uv run pytest` fails on this Windows setup with a trampoline error).
- Never commit `.env`, checkpoints or anything under `sae_pipeline_outputs/`.
