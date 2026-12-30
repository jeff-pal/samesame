# SameSame

A research codebase for identity resolution: applicant matching for US higher-ed admissions.
Each incoming application row is **the same applicant**, **a new applicant**, or **unsure**.
SameSame runs six solutions on the same seeded data with known answers, compares them, and
measures what each one buys. It is a CLI and a library, not a service: nothing here takes requests.

The write-up lives at **[jeffpalheta.com/deep-dives/identity-resolution](https://www.jeffpalheta.com/deep-dives/identity-resolution)**: a 17-chapter course whose
every number comes from this repo (`ss export-site`, below).

- **Why it matters:** "one applicant, one row". Duplicates inflate the counts a university reports
  to the federal ACTS admissions survey. A false merge hides a real applicant.
- **The hook:** *ghost students*, fake applicants that exist to collect aid, are an identity
  problem too. The last chapter treats a ring of fake rows as one actor.
- **Offline by default.** The LLM judge has a **simulated** mode, so no API key is needed.
  Switch to Claude, OpenAI or a local Ollama model with one flag.

All data is synthetic, seeded, and has known answers. The university is unnamed. No SSNs.

## Quick start

```bash
cd samesame
python3 -m venv .venv && source .venv/bin/activate     # or: uv venv && source .venv/bin/activate
pip install -e ".[all]"                                 # or: uv pip install -e ".[all]"

ss demo        # the whole story, step by step
pytest         # all tests, including the CI gate
```

Python 3.11 or newer. `make setup`, `make demo`, `make test` and `make gate` do the same.

## Solutions

All six sit behind one `Matcher` protocol and are scored by the same eval.

| Name | File | Idea |
|---|---|---|
| `exact` | `matchers/exact.py` | ID or exact name + birth date. The baseline floor. |
| `fuzzy` | `matchers/fuzzy_rules.py` | Hand-weighted similarity score |
| `fs` | `matchers/fellegi_sunter.py` | Fellegi-Sunter from scratch: m/u probabilities, EM, weights in bits |
| `splink` | `matchers/splink_matcher.py` | The same model via Splink + DuckDB |
| `llm` | `matchers/llm_judge.py` | FS decides easy rows; an LLM judges the gray zone |
| `llm+rag` | same + `rag/` | The judge also gets the admissions rules and similar past reviews |

## The pipeline

Cheapest stage first.

```
batch ─► 0 ID pass ─► 1 standardize ─► 2 block ─► 3 compare ─► 4 score ─► 5 decide ─┬─► link
         source_id +   normalize.py     blocking.py features.py  matchers/  two       ├─► new
         source_system                                                     thresholds └─► gray zone
         matchers/base.py                                                                   │
                                  LLM judge (llm/) + RAG (rag/) ◄───────────────────────────┘
                                      │ match / new (confident)        │ unsure
                                      ▼                                ▼
                                    link / new                 6 human review (review.py)      
                                                                      │
                                    precedents.jsonl  ◄───────────────┤  (RAG reads these next time)
                                    golden/labels.jsonl ◄─────────────┘  (the eval set grows)
```

| Stage | Code | Run it |
|---|---|---|
| Data and golden set | `generator.py` | `ss generate` |
| Standardize | `normalize.py` | `ss explain b2-0151` (stage 1) |
| Block | `blocking.py` | `ss explain ...` (stage 2); "blocking recall" in `ss eval` |
| Compare | `features.py` | `ss explain ...` (stage 3) |
| Score | `matchers/` | `ss match fs --batch 2`, `ss fs-params` |
| Decide (link / new / gray zone) | `matchers/base.py` | `--upper/--lower` in each matcher |
| LLM judge, RAG | `llm/`, `rag/` | `ss match llm --batch 2`, `ss match llm+rag --batch 2` |
| Human review | `review.py` | `ss review --batch 2 [--oracle]` |
| Evals and CI gate | `evaluate.py`, `tests/test_matchers.py` | `ss eval`, `ss errors fs`, `pytest` |

The ID pass uses a crosswalk of known IDs per source system. A `source_id` links only when it
belongs to the same system, and a generation guard blocks an ID reused for a different person.

## Commands

```bash
ss generate [--people N --batches N --seed N]   # make data
ss eval --batch 2                               # all matchers, one table
ss match fs --batch 2                           # one matcher + example errors
ss explain b2-0151                              # one row through every stage
ss fs-params                                    # learned m, u, weights
ss errors fs --batch 2                          # mistakes grouped by damage type
ss rings --batch 5 [--keys phone,zip,email --min-people 5]   # ghost rings: groups with too many people
ss review --batch 2 [--oracle]                  # gray zone -> precedents + golden labels
ss bench --seeds 1,2,3                          # every matcher on several seeds: mean, std, min, max
ss sweep fs --batch 2                           # one fit, a grid of link bars and margins
ss export-site --out DIR [--parity DIR]         # static JSON for the course site (make export)
make exercises                                  # rebuild standalone notebooks from exercises/src
make gate                                       # the CI eval gate
pytest -q
```

`--day` still works as an alias of `--batch`.

## Data

`ss generate` writes to `data/`:

- `registry.jsonl`: the university's clean registry (batch 1).
- `batch_02.jsonl` to `batch_05.jsonl`: damaged uploads from different source systems.
  Batch 2 = `legacy_sis`, 3 = `common_app`, 4 = `test_scores`, 5 = `events`.
- `truth.json`: the right answer for each row, plus damage tags. Only `evaluate.py` and the
  oracle reviewer read it. Matchers never do.
- `admissions_rules.md`: local knowledge that RAG puts in the judge's prompt.

Traps are planted on purpose, because they cause false merges or duplicates: twins, namesakes,
parent/child (`Jr.`), "bait" new applicants, reapplicants, people who moved, alumni who return
as graduate applicants (`level_changed`), reused IDs (`id_collision`, 6 rows in batch 2), and a
ghost ring (12 rows in batch 5).

## Results on the default data (seed 42, batch 2)

Batch 2 comes from `legacy_sis`: 605 rows, with IDs dropped or regenerated and local program
codes like `GR-MBA-FT`.

| Matcher | Precision | Recall | False merges | Duplicates | Review | LLM calls |
|---|---|---|---|---|---|---|
| exact | 1.000 | 0.613 | 0 | 220 | 0 (0.0%) | - |
| fuzzy rules | 1.000 | 0.525 | 0 | 104 | 166 (27.4%) | - |
| Fellegi-Sunter (ours) | 1.000 | 0.938 | 0 | 1 | 36 (6.0%) | - |
| Splink | 1.000 | 0.909 | 0 | 5 | 48 (7.9%) | - |
| LLM judge | 1.000 | 0.944 | 0 | 1 | 33 (5.5%) | 36 |
| LLM judge + RAG | 1.000 | 0.944 | 0 | 1 | 33 (5.5%) | 36 |

- **Exact** never merges wrongly, and leaves 220 duplicates.
- **Fuzzy rules** are safe but timid: 27% of rows go to a person.
- **Fuzzy recall is below exact**: of the 349 rows exact links on name + birth date, fuzzy links 227. The rest moved or carry a legacy program code, so the hand-set weights lose the contact and program points and the score stays under 0.85 (85 go to review, 37 become duplicates).
- **Fellegi-Sunter** learns its weights with no labels and does most of the work.
- **The judge** sees only the gray-zone rows: fs's 36 reviews drop to 33.
- **RAG has no measured effect here**: the judge reads the admissions rules (it decodes `GR-FIN-MS`), but the code-only rows have no birth date, email or phone to confirm them, so they still go to a person; precedents barely change the simulated judge.
- **Link threshold 0.995** is a chosen precision margin: a false merge costs more than a duplicate.
- Judge numbers come from the *simulated* judge. Run `ss eval --llm anthropic` for real ones.

## Experiments

Results go to `results/<name>/` as `results.json` and `report.md`.

```bash
make bench            # ss bench: every matcher on several seeds (fresh data per seed in .cache/bench)
make sweep            # ss sweep: re-decide one fit over a grid of bars, like the course's sliders
```

`ss bench` answers "is this a property of the method or of seed 42?". `ss sweep` answers "what
does each bar buy?" without refitting.

## The course export (`ss export-site`)

The course on jeffpalheta.com is static. `make export` runs every matcher once and writes what
its pages need as JSON into the site repo (`../jeffpalheta/public/data/samesame`), next to the
exact source of every symbol a chapter shows and the exercise zips. With `--parity` it also writes
parity vectors (`../jeffpalheta/tests/parity`): inputs and this package's answers for the few
functions the site ports to TypeScript (normalize, compare, thresholds, fuzzy weights, Fellegi-Sunter
evidence, the hashing embedder, rings, the data routes). The site's tests replay them, so a port can
never quietly drift from Python. Both folders are deleted and rewritten on every export.

Most chapters link to a practice notebook in `exercises/` that runs **without this repo's code** (only
`pandas`/`numpy`). Notebooks are generated from `exercises/src/*.py`; run `make exercises` to rebuild.
To enable the Colab/Codespaces buttons, set `exercises/config.json`
(`{"repo": "you/your-repo", "branch": "main"}`) and run `make exercises` again.

## Using a real LLM

```bash
export ANTHROPIC_API_KEY=...            # Claude
ss eval --batch 2 --matchers llm,llm+rag --llm anthropic --model claude-haiku-5-5 \
        --price-in 1 --price-out 5     # USD per million tokens, for the cost column

export OPENAI_API_KEY=...               # OpenAI, or any compatible server via OPENAI_BASE_URL
ss eval --llm openai --model <model>

ollama pull llama3.1                    # local: no data leaves the machine
ss eval --llm ollama --model llama3.1
```

Answers are cached in `.cache/llm/`. An invalid answer is retried, then becomes "unsure", and is
never saved. The **simulated judge** (`SimulatedJudge` in `llm/judge.py`) is a rule-based
stand-in, not a language model. Use it to learn the pipeline.

## Project layout

```
src/samesame/
  generator.py        synthetic registry, damaged batches, ground truth
  models.py           Record, Truth, Decision, Candidate (Pydantic)
  normalize.py        standardize names and program titles
  blocking.py         candidate pairs
  features.py         similarity features per pair
  matchers/           exact, fuzzy_rules, fellegi_sunter, splink_matcher, llm_judge, base
  llm/                schema, prompt, providers, judge (real + simulated)
  rag/                embeddings, precedent store, admissions rules
  review.py           review loop -> precedents + golden labels
  evaluate.py         metrics, errors by damage, gate
  rings.py            ghost rings: union-find over shared contact keys
  experiments.py      ss bench and ss sweep
  course/             the course export: views, static JSON, parity vectors, exercises
  cli.py              the `ss` command
exercises/            standalone notebooks (starter + solutions + data)
tests/                pytest suite; test_matchers.py holds the CI gate
```

## Known gaps

- The crosswalk exists but is pre-seeded and static. It is not learned from new batches.
- One row per person per batch. Real feeds have one row per application or enrollment.
- No clustering step: each row links to at most one registry row. `ss rings` adds a small one for ghost rings.
- Precedents live in JSONL and vectors in numpy, not pgvector.
- Real LLM providers are untested against live APIs (tested with a fake provider only).
