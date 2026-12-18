# tind — inductive policy-topic extraction from Italian parliamentary debates

Code for a study on extracting **policy topics** from speeches in the Italian Chamber of Deputies
(2008–2022) with open LLMs. Topics are extracted from each text in free form, instead of being
assigned from a fixed taxonomy. The project asks two questions:

1. **Topic equivalence.** How can we decide automatically whether two freely written topics refer
   to the same policy? Cosine similarity with several encoders and an LLM judge are compared with
   human judgements.
2. **Extraction.** How well does an open LLM extract topics, compared with human annotations?
   Four prompt conditions are compared: no taxonomy labels, CAP labels, EuroVoc labels, or both.

A *unit* is all the speeches given by one deputy in one sitting. Each unit has 0–2 topics.
A policy topic is a measure that one can be for or against, such as a law, a decree, an amendment,
a funding decision or a requested policy. It is written as a short, neutral noun phrase.

## Status

| Stage | Command | Status |
|---|---|---|
| 2. Taxonomy labels (EuroVoc, CAP) | `tind labels` | done |
| 3. LLM extraction | `tind extract` | done for the `none` condition |
| 4. Pairs for equivalence annotation | `tind pairs` | done (aligned pairs) |
| 0–1, 5–8. Loading, checks, equivalence scores, evaluation, paper tables | — | to do |

## Installation

Python 3.11 or later (developed with 3.12).

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU build, only needed for CAP
pip install -r requirements.txt                                        # also installs the `tind` command
```

For CPU only, install `torch` from PyPI instead.

## Configuration

**Secrets** go in a `.env` file in the project root. It is ignored by git; copy `.env.example` to
start one.

| Variable | Used by | Meaning |
|---|---|---|
| `OPENAI_BASE_URL` | `tind extract` | OpenAI-compatible endpoint (vLLM, Ollama), e.g. `http://localhost:8000/v1` |
| `OPENAI_API_KEY` | `tind extract` | Any non-empty string if the endpoint has no authentication |
| `KEVLAR_API_URL` | `tind labels eurovoc` | Kevlar server (see below) |
| `KEVLAR_TOKEN` | `tind labels eurovoc` | Optional; sent as the `Token` header |
| `HF_TOKEN` | `tind labels cap` | Optional Hugging Face token (the CAP model is public) |

**Parameters** live in `configs/`. The code contains no hard-coded paths.

| File | Contents |
|---|---|
| `paths.yaml` | Input and output folders for every stage |
| `models.yaml` | LLM generation parameters (temperature, samples, max tokens, JSON mode), with per-model overrides |
| `taxonomies.yaml` | Kevlar model and threshold, CAP model, top-k, confidence threshold |
| `pairs.yaml` | Seed, annotator aliases and pair proportions for stage 4 |

**Prompts** are in `prompts/` and are written in Italian. `guidelines_short.txt` is a zero-shot
summary of the annotation guidelines and is included in every extraction prompt.
`extract_<condition>.txt` is the template, with `{{GUIDELINES}}`, `{{AGENDA_ITEM}}`, `{{PHASE}}`
and `{{TEXT}}` placeholders.

## Data

The data is not part of the repository. The commands read the topic annotation workbooks
(`v3-<annotator>.xlsx`), one row per unit. From these files `tind labels` and `tind extract` read
only the unit metadata and text, never the annotations, so gold labels cannot leak into the prompts.

## Usage

### Taxonomy labels (stage 2)

```bash
tind labels eurovoc v3-<annotator>.xlsx   # -> data/processed/labels/eurovoc.jsonl
tind labels cap v3-<annotator>.xlsx       # -> data/processed/labels/cap.jsonl
```

- **EuroVoc** labels come from a [Kevlar](https://github.com/dhfbk/kevlar) server (model `it`).
  Kevlar needs two changes from its defaults:
  - **Text length:** Kevlar cuts its input at 128 tokens (`max_length` in `src-api/server.py`).
    Raise it to 512, the length the models were trained with.
  - **Language:** start the server with `CLASSLANG=it` to get Italian label descriptions.
- **CAP** labels come from
  [`classla/ParlaCAP-Topic-Classifier`](https://huggingface.co/classla/ParlaCAP-Topic-Classifier).
  It is downloaded on the first run into `models/hf/` and runs locally, on a GPU if one is available.

Each unit is classified once: the text is cut at the model's 512 tokens, with the agenda item as
the title for EuroVoc and no title for CAP. All returned labels are saved with their scores, and
the threshold and top-k from `taxonomies.yaml` are applied when the labels are used.

### LLM extraction (stage 3)

```bash
tind extract v3-<annotator>.xlsx <model>                          # condition "none"
tind extract v3-<annotator>.xlsx <model> --dry-run                # show the first prompt, call nothing
tind extract v3-<annotator>.xlsx <model> --limit 5 --n-samples 0  # quick test
```

- **Output:** `outputs/runs/<condition>/<model>/predictions.jsonl`, plus `meta.json` with the
  model, the parameters, the prompt hashes and the date. Each condition has its own folder.
- **Runs:** one run at temperature 0 (`sample_idx` 0), plus `n_samples` runs at a higher
  temperature to measure stability.
- **Output format:** the JSON output is constrained to `{"topics": [{"topic": ...}]}`. An invalid
  answer gets one retry; if it fails again it is recorded as `invalid_json` and never dropped.
- **Truncated prompts:** if the server cut the prompt to fit its context window (Ollama does this
  silently), the answer is recorded as `error` and is not cached.

### Equivalence annotation sheets (stage 4)

```bash
tind pairs v3-<annotator1>.xlsx v3-<annotator2>.xlsx [--dry-run]
```

This command builds or updates one annotation workbook per equivalence annotator in
`outputs/annotation/`. Updates are incremental: pairs are merged on `pair_id`, existing
annotations are kept, and every input and output is backed up before writing.

### Resuming

`tind labels` and `tind extract` can be interrupted and rerun with the same command. Results are
appended as soon as they are ready. On a rerun, units already done are skipped and failed ones are
retried. LLM responses are also cached on disk (`outputs/cache/llm/`), keyed by model, prompt and
parameters.

## Repository layout

```
configs/          parameters (no paths in the code)
prompts/          extraction prompts and guideline summary (Italian)
src/tind/
  cli.py          single entry point (`tind`)
  io.py           reading workbooks and JSONL
  schemas.py      pydantic models of all intermediate files
  pairs.py        stage 4
  extract.py      stage 3
  llm/            OpenAI-compatible client and response cache
  taxonomies/     stage 2: eurovoc.py (Kevlar), cap.py (ParlaCAP)
tests/            pytest suite
```

Every intermediate file is JSONL, validated against the models in `src/tind/schemas.py`.
`CLAUDE.md` describes the full design: data, pipeline, schemas and metrics.

## Tests

```bash
pytest
```
