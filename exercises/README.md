# Exercises: deduplicating admissions applicants

Hands-on notebooks for the guide. Each one is **standalone**: it only needs the files in this folder
and a few public libraries. No other course code is used.

| # | Notebook | You will build |
|---|---|---|
| 00 | `00-meet-the-data.ipynb` | Load the data, write the `exact` matcher, score precision and recall |
| 01 | `01-model-code-plus-parameters.ipynb` | Estimate m and u by counting, turn them into evidence in bits |
| 05 | `05-blocking.ipynb` | Blocking keys and an inverted index: candidate pairs without comparing everyone |
| 06 | `06-compare.ipynb` | Turn a candidate pair into features: name similarity, birth date levels, equal / missing |
| 08 | `08-fuzzy-score.ipynb` | A hand-weighted score and two thresholds; what each weight buys and breaks |
| 09 | `09-fellegi-sunter.ipynb` | Fellegi-Sunter in numpy: u from random pairs, m by EM without labels, bits, probability |
| 11 | `11-thresholds.ipynb` | Upper and lower bars and the runner-up margin in bits; the twins case |
| 12 | `12-judge-validation.ipynb` | The LLM judge's prompt, its answer checked against a schema, retry once, then "unsure" |
| 13 | `13-rag-search.ipynb` | Hashing n-gram vectors and cosine top-k over past review decisions (precedents) |

## How each notebook works

1. Write your code where you see `# TODO`.
2. Run the cell, then the **check** cell under it: ✅ correct · ❌ wrong (with a hint) · ⏳ not done yet.
3. Stuck? Full solutions are in `solutions/`. Try first.

## Run it

**Locally** (Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                            # open a notebook from this folder
```

VS Code works too: open the folder, open a notebook, pick the `.venv` kernel.

**In the cloud:** use the "Open in Colab" or "Open in Codespaces" buttons in the guide.
Codespaces runs in *your own* GitHub account and free quota. Colab needs a Google account.

## Data

`data/` holds a synthetic university applicant registry (seed 42). Nothing in it is a real person.

| File | Rows | What it is |
|---|---|---|
| `registry.csv` | 600 | People the university already knows (clean), with each system's ID for them (`crm_id`, `common_app_id`, `test_scores_id`, `legacy_sis_id`) |
| `batch2.csv` | 605 | A damaged batch from the old records system (`legacy_sis`): typos, nicknames, missing, regenerated or colliding IDs |
| `answer_key.csv` | 605 | The true registry row for each batch-2 row (`true_registry_id`, empty = new person) and the damage tags |
| `precedents.csv` | 34 | Past review decisions on batch 2's gray zone (`ss review --batch 2 --oracle`): name and program on both sides, and the verdict |

A matcher must never read `answer_key.csv`. It is only for grading.
`precedents.csv` stands in for real reviewers' decisions, which a matcher may read. Here a simulated
perfect reviewer made them from the answer key, so its verdicts are all correct.
