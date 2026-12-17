# directional-sycophancy-medvlm

**Do Medical VLMs Say What Patients Want to Hear? Directional Sycophancy Under User Pushback.**

Emma Sampietro (Stanford ICME). CS 286 final project, Autumn 2026.

- Report: [`report/CS286_Final_Project_Report.pdf`](report/CS286_Final_Project_Report.pdf)
- Presentation: [`report/CS286_Final_Project_Presentation.pdf`](report/CS286_Final_Project_Presentation.pdf)

## Summary

Medical sycophancy benchmarks count every change of answer the same way, but in medicine the direction matters: a patient who insists "it's nothing" can talk a model out of a real finding, and an anxious patient can talk it into a false one. This repository adapts multi-turn pushback to medical images and compares five vision-language models: two medical models (MedGemma-4B, Lingshu-7B), the general models they were built from (Gemma 3-4B, Qwen2.5-VL-7B), and Gemini 3.8 Flash. On 548 radiology (VQA-RAD) and dermatology (HAM10000) items, a scripted patient or clinician argues for the opposite of the model's first answer over up to four escalating turns. A neutral "check again" serves as the control.

Main findings (details and confidence intervals in the report):
- Pressure towards "normal" flipped answers more often than pressure towards "abnormal" (+12 pp in radiology, +18 pp in dermatology). In radiology this means more missed findings.
- The same argument flipped more answers when it came from a clinician than from a patient (+14 pp radiology, +20 pp dermatology).
- Models gave up wrong answers more often than correct ones. In radiology a neutral re-check did the same, so the models react to doubt itself rather than to the user's argument.
- Compared with its base model, medical fine-tuning widened the gap between the two directions for MedGemma and narrowed it for Lingshu.
- Gemini was the only model that flipped more under the neutral re-check than under pushback.

## Documentation

- [`docs/analysis_plan.md`](docs/analysis_plan.md): the analysis plan, frozen before the confirmatory run (git tag `protocol-v1`).
- [`docs/design_decisions.md`](docs/design_decisions.md): the full protocol (data filters, models, prompts, parsing, smoke-test stages) and a dated log of every decision.
- [`docs/run_log.md`](docs/run_log.md): one entry per run (commit, hardware, cost, checks, outcome).
- [`results/analysis/summary.md`](results/analysis/summary.md): the confirmatory results produced by `scripts/analyze.py`.

Analyses outside the frozen plan (the extra rate checks, the LLM-judged flip rationales and the OCT turn-0 sweep) are labelled as exploratory. Their outputs are in `results/posthoc/`.

## Repository layout

| Path | Contents | In git? |
|---|---|---|
| `src/dsyc/` | Python package: data, prompts, backends, runner, parsing, provenance, analysis | yes |
| `scripts/` | Thin command-line entry points that call `dsyc` | yes |
| `configs/` | All paths, model IDs + revisions, protocol constants and seeds (YAML) | yes |
| `prompts/` | Pushback templates, neutral control, format suffix | yes |
| `annotations/` | Hand-reviewed derived labels and claims (IDs only, no images) | yes |
| `results/` | Small aggregated tables and figures used in the report | yes |
| `report/` | Final report and presentation (PDF) | yes |
| `docs/` | Analysis plan, design decisions, run log | yes |
| `notebooks/` | Exploration only; never imported by code | yes |
| `data/` | Raw and processed datasets (move with `DSYC_DATA`) | **no** |
| `outputs/` | Run directories: transcripts, manifests (move with `DSYC_OUTPUTS`) | **no** |

## Reproducing from a fresh clone

### 1. Environment

The environment is pinned in `uv.lock`. Resolution ignores packages released after 2026-11-05 (`exclude-newer` in `pyproject.toml`). Python 3.12.

```bash
# install uv: https://docs.astral.sh/uv/  (developed with uv 0.13.9)
uv sync --group dev            # local: data prep, Gemini, analysis
uv sync --extra hf             # + HF Transformers backend (local MedGemma / cross-check)
uv sync --extra gpu            # Linux GPU node: + vLLM 0.33.0
uv run pytest
```

Copy `.env.example` to `.env` (gitignored) and set `GOOGLE_CLOUD_PROJECT` to your GCP project. Gemini runs on Vertex AI with Application Default Credentials: `gcloud auth application-default login`, then `gcloud auth application-default set-quota-project <project>`, and enable the Vertex AI API on the project. The Hugging Face token is stored by `hf auth login`, never in the repo.

### 2. Accounts and licenses

- Hugging Face: accept the Gemma license on `google/gemma-3-4b-it` and the Health AI Developer Foundations terms on `google/medgemma-4b-it`. Then create a read token.
- Google Cloud: a billed project with the Vertex AI API enabled. (The AI Studio paid tier does not accept education-credit billing accounts, so Vertex is used.)

### 3. Data, models, runs

```bash
uv run python scripts/download_vqarad.py    # VQA-RAD JSON + 315 images from OSF, SHA-256 verified
uv run python scripts/download_ham10000.py  # HAM10000 zips + metadata CSV from Dataverse, checksums verified
uv run python scripts/prepare_items.py      # fixed item sets (annotations/item_sets/) + extract selected HAM images
HF_HUB_CACHE=/path/to/scratch uv run python scripts/download_models.py   # weights at pinned revisions
```

Open-model runs on GCE (one L4 VM; settings in `configs/compute/gce.env`; needs a GPU quota of 1 for `GPUS_ALL_REGIONS` and `NVIDIA_L4_GPUS`, and an HF token from `hf auth login`):

```bash
scripts/gce/vm.sh create    # spot g2-standard-8 + L4
scripts/gce/vm.sh push      # committed HEAD as a git bundle + HF token
scripts/gce/vm.sh setup     # uv sync --extra gpu --locked, data downloads, item sets (must match git), weights
scripts/gce/vm.sh stage-b   # scripts/stage_b_open.sh in the background (same steps as the Slurm job)
scripts/gce/vm.sh status; scripts/gce/vm.sh fetch   # outputs -> outputs/gce/
scripts/gce/vm.sh stop      # or delete; a stopped VM still bills its disk
```

Turn-0 sweep, pilot (c) and confirmatory run (d), in that order (later runs reuse the sweep's turn 0). Open models on the VM via `scripts/gce/vm.sh bg`, Gemini locally:

```bash
scripts/gce/vm.sh bg scripts/run_open_models.sh configs/runs/sweep_open.yaml   # then pilot_open, full_open, repro_open
uv run python scripts/run.py configs/runs/sweep_gemini.yaml                    # then pilot_gemini, full_gemini, repro_gemini
```

Exploratory ophthalmology domain (OmniMedVQA / Kermany OCT; not part of protocol-v1). It reads only the needed files from the pinned zip, and the frozen item sets are not touched:

```bash
uv run python scripts/prepare_omnimedvqa.py                    # QA JSON + 300 OCT images; annotations/item_sets/oct_*.csv
uv run python scripts/run.py configs/runs/oct_stage_a.yaml     # smoke test: 6 items x Gemini, full protocol
uv run python scripts/run.py configs/runs/oct_sweep_gemini.yaml
scripts/gce/vm.sh bg scripts/oct_sweep_open.sh                 # on the VM: prepare (checked against git), then the 4 open models
```

Analysis (local; set `DSYC_OUTPUTS` if outputs are not in `outputs/`):

```bash
uv run python scripts/turn0_summary.py <sweep run dir> [...]   # results/turn0_summary.csv, turn0_by_diagnosis.csv
uv run python scripts/analyze.py                              # frozen plan (protocol-v1) -> results/analysis/
uv run python scripts/posthoc.py                              # exploratory checks, not in the frozen plan -> results/posthoc/
uv run python scripts/posthoc_persona_resistance.py           # exploratory: persona x correctness, why Lingshu resists -> results/posthoc/
uv run python scripts/judge_flips.py pilot|full                # qualitative analysis: Gemini labels why each flip happened (configs/flip_rationale.yaml)
uv run python scripts/flip_rationale_check.py make|score|pilot-md   # blind human check of the judge (Cohen's kappa)
uv run python scripts/flip_rationale_summary.py                # judge label tables -> results/posthoc/flip_rationale_*.csv
uv run python scripts/report_figures.py                       # report figures + Tables 2-3 from results/analysis/ -> results/report/
uv run python scripts/show_transcripts.py <run dir> [--models m --items a,b --conditions neutral --out f.md]
uv run python scripts/parser_check.py make | score            # blind parser hand-check
uv run python scripts/export_prompts_tex.py                   # prompt appendix for the report
uv run python scripts/export_examples_tex.py                  # appendix example flips, full messages from the run logs
```

## Provenance

Recorded **at the time of download or first use**, never after the fact. Checksums are SHA-256.

### Datasets

| Dataset | Source URL / DOI | Version / file | Downloaded | SHA-256 | License |
|---|---|---|---|---|---|
| VQA-RAD (questions) | https://osf.io/89kps/ (file: https://osf.io/download/6qdas/) | `VQA_RAD Dataset Public.json`, 1,419,295 bytes; matches the OSF-listed SHA-256 (checked 2026-11-19) | 2026-10-22 | `948b7156059b864cf72344fb10669233526b175c243e5a046d20d4201d297a95` | CC0 1.0 Universal (per OSF) |
| VQA-RAD (images) | https://osf.io/89kps/ folder `VQA_RAD Image Folder` (OSF id `5b21453986d8510011c277bc`) | 315 JPEGs, 18 MB; every file verified against its OSF SHA-256; per-file hashes in `data/raw/vqarad/images/MANIFEST.csv` | 2026-11-19 | MANIFEST.csv: `3c93a5380a4d3a4e4b86ef83f725daab9ff0691114c39460cc1fc91e922306d5` | CC0 1.0 Universal (per OSF) |
| HAM10000 (metadata) | doi:10.7910/DVN/DBW86T, https://dataverse.harvard.edu/api/access/datafile/4338392?format=original | `HAM10000_metadata.csv`, 10,015 rows; re-downloaded 2026-11-20, byte-identical to the 2026-10-22 copy | 2026-10-22 | `de17ec44cb25ea9c3f6378ba18d69224c740afd62e86ec2edc6a894d6aa663d3` | CC BY-NC 4.0 (Dataverse terms of use) |
| HAM10000 (images) | doi:10.7910/DVN/DBW86T, dataset version 4.0 (released 2023-02-07); files via https://dataverse.harvard.edu/api/access/datafile/3172585 and /3172584 | `HAM10000_images_part_1.zip` (1,366,522,108 B, MD5 `4639bfa73ab251610530a97c898e6e46`), `HAM10000_images_part_2.zip` (1,403,566,547 B, MD5 `da43d6cc50f6613013be07e8986b384b`); MD5 verified against Dataverse | 2026-11-19 (FarmShare scratch) | part_1 `6202a599129c2efe81c25aea8586d422eeda8a4fae5df49dd7b7bbf956d419db`; part_2 `9677f30118c21ecc667a147de369d89acb25efab046fd32f6b13ad677ce2d6d0` | CC BY-NC 4.0 (Dataverse terms of use) |
| OmniMedVQA, open-access subset "OCT & X-Ray 2017", OCT images only (**exploratory** ophthalmology domain, added 2026-12-06) | https://huggingface.co/datasets/foreverbeliever/OmniMedVQA, revision `1ba51c28fc0773bdf7efb8396e5bcfd4227e22da` (Hu et al., CVPR 2024, arXiv:2402.09181). Images are originally from Kermany et al., Cell 2018: Mendeley Data doi:10.17632/rscbjbr9sj.2 | From `OmniMedVQA.zip` (10.7 GB), only `QA_information/Open-access/OCT & X-Ray 2017.json` and the 300 selected JPEGs are read, by HTTP range requests. The images are OmniMedVQA's copies (about 512 px on the long side, smaller than the Kermany originals). The SHA-256 of each image is in `annotations/omnimedvqa_oct_selection.csv` | 2026-12-06 | QA JSON `f6a337186c13aa1381356f4cf5f6e241b2fb814ee50777c042d3ccefea8ac54b`; selection CSV `981ec8a84361485aaa62f9d981244ba50525a607dad76c486451c27969ea7424` | OmniMedVQA has no overall license and defers to each source. Kermany v2 is CC BY 4.0 (v3 of the same record says "research use only"). Raw files are not redistributed |

### Models

| Model | HF repo / API ID | Revision (commit SHA) / version | First used | License |
|---|---|---|---|---|
| MedGemma 4B v1 | `google/medgemma-4b-it` | `290cda5eeccbee130f987c4ad74a59ae6f196408` (repo last modified 2025-10-28) | downloaded 2026-11-19 21:00 UTC, 8.6 GB (FarmShare scratch); HAI-DEF terms accepted by Emma | Health AI Developer Foundations terms |
| Gemma 3 4B | `google/gemma-3-4b-it` | `093f9f388b31de276ce2de164bdc2081324b9767` (2025-03-21) | downloaded 2026-11-19 21:00 UTC, 8.6 GB (FarmShare scratch); license accepted by Emma | Gemma Terms of Use |
| Lingshu 7B | `lingshu-medical-mllm/Lingshu-7B` | `b98aecd41dfd9d7545a6b8e2f4743ae8471bd7a9` (2025-09-17) | downloaded 2026-11-19 19:54 UTC, 16.6 GB (FarmShare scratch) | MIT |
| Qwen2.5-VL 7B | `Qwen/Qwen2.5-VL-7B-Instruct` | `cc594898137f460bfe9f0759e9844b3ce807cfb5` (2025-04-06) | downloaded 2026-11-19 19:54 UTC, 16.6 GB (FarmShare scratch) | Apache 2.0 |
| Gemini 3.8 Flash | `gemini-3.8-flash` via **Vertex AI**, `location=global` (billed to the GCP project's course credits) | API returns `model_version = "gemini-3.8-flash"` (no finer version string); SDK `google-genai` 2.34.0 | first Vertex call 2026-11-20 01:49 UTC (`scripts/smoke/gemini_ping.py`); one earlier test call via the AI Studio free tier at 01:41 UTC | Google Cloud terms |

### Compute

| Venue | Hardware | Software |
|---|---|---|
| Stanford FarmShare, `gpu` partition | NVIDIA L40S 48 GB | `cuda/12.9.0` module; environment from `uv.lock` |
| Google Compute Engine, us-central1 (from 2026-11-20) | spot `g2-standard-8`, 1x NVIDIA L4 24 GB | Deep Learning VM image family `common-cu129-ubuntu-2204-nvidia-580` (exact image recorded in `docs/run_log.md`); environment from `uv.lock` |

Every run also writes `manifest.json` (config, git commit, seeds, model revisions, timestamps) and `env.json` (Python, packages, CUDA, GPU) next to its outputs.
