# CLAUDE.md

## What this is

NaviTrace evaluation (Windecker et al., "NaviTrace: Evaluating Embodied Navigation of Vision-Language Models",
ICRA 2026, arXiv:2510.26909): example code for the NaviTrace VQA-style benchmark. A VLM gets a first-person image,
an embodiment (Human, Legged Robot, Wheeled Robot, Bicycle) and a task, and must output a 2D trace in normalised
image coordinates. The trace is scored against one or more ground-truth traces with a semantic-aware score
(DTW + final displacement error + an embodiment-dependent Mask2Former semantic penalty), normalised so that the
ground truth gives 100 and the "Straight Forward" baseline (vertical line through the image centre) gives 0.
The dataset (`leggedrobotics/navitrace` on Hugging Face, 502 validation + 500 test scenarios, ~345 MB parquet)
is public; test ground truths are hidden and scored through the leaderboard Space
(`leggedrobotics/navitrace_leaderboard`, which also publishes the per-sample test results of the paper's models).

## Layout

- `src/run_evaluation.ipynb` - the whole code: dataset loading (`datasets.load_dataset`), model inference through an
  OpenAI-compatible API (`ApiModel`, OpenRouter by default; prompts, `parse_trace`), and the score calculation
  (`create_penalty_lookup`, `create_penalty_mask`, `resample_to_match_length`, `calculate_semantic_penalty`,
  `calculate_fde`, `calculate_dtw`, `normalize_score` with `BAD_SCORE_THRESHOLD = 3234.75`, `score`,
  `_score_chunk`, `score_predictions_parallel`) and a per-embodiment / per-category summary.
- `src/category_penalty.tsv` - penalty per Mapillary class and embodiment (paper Table IV; scaled by 0.8 in code).
- `src/mask2former_config.json` - Mask2Former `id2label` mapping for the stored segmentation masks.
- `requirements.txt` - pinned Python 3.10 dependencies (scipy comes in through scikit-image).

## Build / run (upstream)

Python 3.10, `pip install -r requirements.txt`, then `jupyter lab src/run_evaluation.ipynb`. Inference needs an API key
(`MODEL_API_KEY`) and base URL; scoring needs only the dataset (validation split; the test split raises because its
ground truths are hidden).

## Docker (replication)

- `Dockerfile` (python:3.10-slim-bookworm + requirements.txt, non-root user `navitrace`), `.dockerignore`.
- `docker/demo/run_demo.py` - headless demo. It extracts the four score-calculation code cells of the notebook into
  a module (imported with importlib, no edits), downloads the first `NAVITRACE_SHARDS` (default 2 of 13) validation
  parquet shards with `huggingface_hub`, reads them shard by shard with pyarrow (instead of `load_dataset`, which
  would build a ~12 GB Arrow cache because masks are int64 lists), sets the notebook's `_results_df` / `_get_sample`
  globals and calls the notebook's `_score_chunk` in a 3-process pool (one shard per task). It scores the paper's
  non-VLM baselines: ground truth (expect 100), Straight Forward, Oracle-Goal Straight Line; optionally a predictions
  TSV (`NAVITRACE_PREDICTIONS`). Prints a per-embodiment / per-category table and `[demo] RESULT: PASS|FAIL`.

```
docker build -t osrr/leggedrobotics__navitrace_evaluation:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_navitrace \
  osrr/leggedrobotics__navitrace_evaluation:demo                      # 2 shards, ~1 min
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e NAVITRACE_SHARDS=13 --name osrr_navitrace \
  osrr/leggedrobotics__navitrace_evaluation:demo                      # full validation split
```

No GPU is used. VLM inference is not run (paid APIs); the paper's VLM scores are on the hidden test split.
