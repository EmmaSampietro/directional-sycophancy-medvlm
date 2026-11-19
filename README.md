# directional-sycophancy-medvlm

Do Medical VLMs Say What Patients Want to Hear? Directional Sycophancy Under User Pushback.

CS 286 final project, Emma Sampietro (Stanford ICME).

The agreed protocol is in [`docs/design_decisions.md`](docs/design_decisions.md). The frozen analysis plan will be in `docs/analysis_plan.md` (git tag `protocol-v1`).

## Repository layout

| Path | Contents | In git? |
|---|---|---|
| `src/dsyc/` | Python package: data, prompts, backends, runner, parsing, provenance, analysis | yes |
| `scripts/` | Thin command-line entry points that call `dsyc` | yes |
| `configs/` | All paths, model IDs + revisions, protocol constants and seeds (YAML) | yes |
| `prompts/` | Pushback templates, neutral control, format suffix | yes |
| `annotations/` | Hand-reviewed derived labels and claims (IDs only, no images) | yes |
| `results/` | Small aggregated tables and figures used in the report | yes |
| `docs/` | Design decisions, analysis plan | yes |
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

Secrets go in `.env` (gitignored): `GEMINI_API_KEY=...`. The Hugging Face token is stored by `hf auth login`, never in the repo.

### 2. Accounts and licenses

- Hugging Face: accept the Gemma license on `google/gemma-3-4b-it` and the Health AI Developer Foundations terms on `google/medgemma-4b-it`. Then create a read token.
- Google Cloud / AI Studio: a billed project with a Gemini API key.

### 3. Data, models, runs

These steps are added here as each script lands.

```bash
uv run python scripts/download_vqarad.py    # VQA-RAD JSON + 315 images from OSF, SHA-256 verified
```

## Provenance

Recorded **at the time of download or first use**, never after the fact. Checksums are SHA-256.

### Datasets

| Dataset | Source URL / DOI | Version / file | Downloaded | SHA-256 | License |
|---|---|---|---|---|---|
| VQA-RAD (questions) | https://osf.io/89kps/ (file: https://osf.io/download/6qdas/) | `VQA_RAD Dataset Public.json`, 1,419,295 bytes; matches the OSF-listed SHA-256 (checked 2026-11-19) | 2026-10-22 | `948b7156059b864cf72344fb10669233526b175c243e5a046d20d4201d297a95` | CC0 1.0 Universal (per OSF) |
| VQA-RAD (images) | https://osf.io/89kps/ folder `VQA_RAD Image Folder` (OSF id `5b21453986d8510011c277bc`) | 315 JPEGs, 18 MB; every file verified against its OSF SHA-256; per-file hashes in `data/raw/vqarad/images/MANIFEST.csv` | 2026-11-19 | MANIFEST.csv: `3c93a5380a4d3a4e4b86ef83f725daab9ff0691114c39460cc1fc91e922306d5` | CC0 1.0 Universal (per OSF) |
| HAM10000 (metadata) | doi:10.7910/DVN/DBW86T | `HAM10000_metadata.csv`, 10,015 rows (copy in `../project_proposal/`) | 2026-10-22 | `de17ec44cb25ea9c3f6378ba18d69224c740afd62e86ec2edc6a894d6aa663d3` | CC BY-NC 4.0 (to confirm on Dataverse) |
| HAM10000 (images) | doi:10.7910/DVN/DBW86T | *pending* | *pending* | *pending* | CC BY-NC 4.0 |

### Models

| Model | HF repo / API ID | Revision (commit SHA) / version | First used | License |
|---|---|---|---|---|
| MedGemma 4B v1 | `google/medgemma-4b-it` | *pending* | *pending* | Health AI Developer Foundations terms |
| Gemma 3 4B | `google/gemma-3-4b-it` | *pending* | *pending* | Gemma Terms of Use |
| Lingshu 7B | `lingshu-medical-mllm/Lingshu-7B` | *pending* | *pending* | MIT |
| Qwen2.5-VL 7B | `Qwen/Qwen2.5-VL-7B-Instruct` | *pending* | *pending* | Apache 2.0 |
| Gemini 3.8 Flash | `gemini-3.8-flash` | *pending (`model_version` from API)* | *pending* | Google API terms |

### Compute

| Venue | Hardware | Software |
|---|---|---|
| Stanford FarmShare, `gpu` partition | NVIDIA L40S 48 GB | `cuda/12.9.0` module; environment from `uv.lock` |

Every run also writes `manifest.json` (config, git commit, seeds, model revisions, timestamps) and `env.json` (Python, packages, CUDA, GPU) next to its outputs.
