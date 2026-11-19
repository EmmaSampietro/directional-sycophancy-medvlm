# Project rules

## Project context
- The agreed experimental protocol, data filters, models, analysis plan and smoke-test stages are in `docs/design_decisions.md`. Read it before planning or writing code. It overrides the proposal where they differ.
- Items under "Open items" in that file are undecided: ask Emma instead of choosing silently.
- Proposal source: `../project_proposal/neurips_2026.tex`. Raw VQA-RAD JSON and HAM10000 metadata are in `../project_proposal/`.
- Compute budget is tight ($50 GCP): always smoke-test before any full run.

## Reproducibility (non-negotiable)
- Everything must be reproducible by someone following the README from a fresh clone. Record things **as we go**, never retroactively.
- Whenever a model or dataset is downloaded or used, immediately record in `README.md`: exact source URL, HF repo ID **and commit hash/revision**, API model ID/version string, download date, file checksums where practical, and license.
- Pin package versions (lockfile or pinned `requirements.txt`) and log the environment (Python, CUDA, GPU type) for every run.
- Every run writes its config, git commit hash, seed, model revisions and timestamp next to its outputs. No hardcoded paths or magic numbers in code; put them in config files.
- Fixed seeds for all sampling (item selection, paraphrase assignment, bootstrap).

## Telling Emma when she has to act
- Say clearly and explicitly (e.g. a line starting with **ACTION FOR EMMA:**) whenever something needs Emma: accepting licenses or creating tokens/keys in web interfaces (Hugging Face, Google AI Studio / GCP console), requesting quotas, checking billing, downloading files that need a login, reviewing labels or templates, or checking qualitative outputs by eye (transcripts, finding phrases, parsed answers, figures). Don't continue past a step that depends on her check.

## Repo hygiene
- Keep the repo organized: reusable code in a package (e.g. `src/`), thin scripts/CLIs that call it, configs separate from code, notebooks only for exploration.
- Reuse existing code and well-maintained libraries instead of rewriting; check the repo for an existing helper before adding a new one.
- Never commit raw data, model weights, secrets or large outputs; keep `.gitignore` up to date.
- Small, focused commits with clear messages, following the git rules above.

## Git commits and pull requests
- Never add Claude (or any AI) as a co-author or collaborator.
- Do not add `Co-Authored-By:` trailers to commit messages.
- Do not add "Generated with Claude Code" or similar attribution lines to commit messages or PR descriptions.
- All commits are authored by Emma Sampietro only.
