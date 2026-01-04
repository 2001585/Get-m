# Memory-Enhanced NPC (GET-M)

Graph-Enhanced Think-in-Memory (GET-M) system for long-term NPC memory using local LLMs.

## Features
- Graph-based memory store (entities + relations)
- Post-thinking memory refinement (TiM-style)
- Memory retention / relationship inference / conflict resolution benchmarks
- Local LLM integration via LM Studio

## Quick Start

### 1) Install

```bash
pip install -r requirements.txt
```

### 2) Configure

You can edit `config/settings.json` or use environment variables.
For GitHub, `config/settings.json` is ignored; copy `config/settings.example.json` if needed.

```bash
export LM_STUDIO_API_BASE="http://localhost:1234"
export LM_STUDIO_MODEL_NAME="llama-2-13b-chat"
```

The client auto-normalizes `/v1` if missing.

### 3) Run API server

```bash
python app.py --server
```

### 4) Run interactive demo

```bash
python examples/long_term_memory_demo.py
```

## Experiments

Run all experiments (memory retention + relationship inference + conflict resolution):

```bash
python tests/run_all_tests.py
```

Analyze results and generate plots:

```bash
python tests/analyze_results.py
```

## Reproducibility

- Relationship inference repeat-run stats and notes: `docs/reproducibility_notes.md`
- Analyze repeat runs and generate error-bar plots:

```bash
python scripts/analyze_relationship_inference_repeats.py
```

- Indirect-question prompt toggle (for A/B runs):
  - Enable (default): leave `RELATIONSHIP_INDIRECT_PROMPT` unset
  - Disable: `RELATIONSHIP_INDIRECT_PROMPT=NONE`

## Project Structure

- `core/` core NPC + memory modules
- `database/` persistence layers (GraphDB / VectorDB)
- `tests/` benchmarking scripts
- `scripts/` setup + utilities
- `results/` experiment outputs

## Notes
- Conflict resolution test supports manual scoring when interactive.
- For non-interactive runs, set `AUTO_SCORE_CONFLICT=1` to auto-score.
  The paper used a single human evaluator, while this repo uses rule-based
  auto-scoring for reproducibility in non-interactive runs.
