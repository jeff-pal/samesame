# TITLE: The LLM judge: build its prompt, check its answer, retry, then "unsure"
# MINUTES: 40
# EXPECT: prompt_lines, CANNED, verdicts, label_answer, outcomes, saved

# %% [markdown]
# # Exercise 12 · The LLM judge: prompt, validation, retry
#
# **Goal:** wrap a language model so that nothing it says can corrupt the registry.
#
# **You will practice:** building text from data, parsing JSON, writing validation rules by hand, and a retry loop.
#
# **Where we are.** Fellegi-Sunter (exercises 09 and 11) decides most rows alone. The rows between the two bars
# (the gray zone) go to a **judge**: a language model that reads the row and its candidates and answers in JSON.
# A model is a text generator. It can answer in prose, break the JSON, or name a record we never showed it.
# This notebook builds the three walls around it:
#
# 1. **The prompt:** the exact text the model reads.
# 2. **Validation:** the answer must fit a schema, and the candidate must be one we offered.
# 3. **Retry, then "unsure":** a bad answer gets one more chance. Still bad: a person decides.
#
# **Analogy:** a form at a government office. The clerk doesn't argue with what you wrote. They check that every
# box is filled, the dates are dates, and the case number exists. A bad form goes back to you once. After that,
# it goes to a supervisor's pile. It never goes into the filing cabinet.
#
# No model runs here and nothing goes over the network: the "model replies" are canned strings.
# The last section shows how to try a real model on your own machine, if you want to.
#
# Checks: ✅ correct · ❌ wrong · ⏳ not done yet. The full solution is in `solutions/12-judge-validation.ipynb`.

# %%
# INCLUDE: _setup.py

# %% [markdown]
# ## Step 1 · The prompt for Rebecca Harris
#
# Rebecca Harris (`b2-0111`) is the hard row from exercise 11: one registry row scores well for her, but not well enough.
# Fellegi-Sunter put her in the gray zone with three candidates. Here they are, with the probability the model gave each.
# Run the cell.

# %%
batch2, registry = load("batch2.csv"), load("registry.csv")
B_BY_ID = {b["record_id"]: b for b in batch2.to_dict("records")}
R_BY_ID = {r["record_id"]: r for r in registry.to_dict("records")}

INCOMING = B_BY_ID["b2-0111"]
# (label, registry id, Fellegi-Sunter probability): what the course app's fs model hands the judge for this row
CANDIDATES = [("A", "r-0315", 0.52757), ("B", "r-0468", 0.00004), ("C", "r-0205", 0.00003)]
SHOWN = {label: rid for label, rid, _ in CANDIDATES}   # what the model is allowed to answer

display(pd.DataFrame([INCOMING] + [R_BY_ID[rid] for _, rid, _ in CANDIDATES])
        [["record_id", "first_name", "last_name", "birth_date", "program", "entry_term", "email"]])

# %% [markdown]
# The judge gets two texts. The **system** text sets the rules of the job; it is the same for every row (given below,
# copied from the course app). The **user** text describes one row. You will write the user text.
#
# Each record becomes **one line**, fields separated by ` | `:
#
# ```
# "Rebecca Harris" | undergraduate "BS Biology" (Fall 2024) | born 01/22/2006 | email … | phone … | zip … | legacy_sis id 5545552
# ```
#
# - Birth date as `MM/DD/YYYY` (storage is ISO, display is US). Missing → `?`.
# - Missing email, phone, ZIP or source ID → `-`.
#
# The whole user text, line by line:
#
# ```
# Incoming: <one line> | from <source_system>
#
# Candidates:
#   A) id r-0315 <one line> | model probability 0.528 | last seen: registry; known to: crm, legacy_sis
#   B) …
#
# Return JSON: {decision: match|new|unsure, candidate_id, confidence, evidence[]}
# ```
#
# - Probability with 3 decimals.
# - `known to`: the systems that already have an ID for that registry row (non-empty `crm_id`, `common_app_id`, …),
#   **sorted alphabetically**, joined by `, `. `last seen: registry` comes first.
#
# **TODO:** write `one_line(row)` and `render(incoming, candidates)`. Return the text as one string (`"\n".join(lines)`).

# %%
SYSTEM = """You resolve applicant records for a US university's admissions office. An incoming record
from one source system must be matched to an existing person in the registry, or declared
a new person.

Rules:
- Merging two different people corrupts the federal admissions report and exposes one
  person's file to another. A duplicate is only an inconvenience.
  When in doubt, answer "unsure"; a person will review it.
- Use only the facts given. Names vary: nicknames, phonetic spellings, typos, dropped accents,
  family name written first, romanization variants, hyphens added or dropped, compound
  surnames cut short.
- Twins share a last name, birth date, address and phone. Different first names in that
  situation usually mean different people.
- A parent and child can share a full name, address and phone. Birth dates decades apart
  mean different people.
- A different birth date is strong evidence of a different person, unless day and month look swapped.
- Precedents are past human decisions at this university. Follow their patterns.

Reply with JSON only, no prose, in exactly this shape:
{"decision": "match" | "new" | "unsure", "candidate_id": "<record_id or null>",
 "confidence": <0..1>, "evidence": ["short reason", ...]}"""


def one_line(row: dict) -> str:
    # BEGIN SOLUTION
    dob = row["birth_date"]
    dob = f"{dob[5:7]}/{dob[8:10]}/{dob[:4]}" if dob else "?"
    return (f'"{row["first_name"]} {row["last_name"]}" | {row["level"]} "{row["program"]}" ({row["entry_term"]}) | '
            f"born {dob} | email {row['email'] or '-'} | phone {row['phone'] or '-'} | "
            f"zip {row['postal_code'] or '-'} | {row['source_system']} id {row['source_id'] or '-'}")
    # END SOLUTION


def render(incoming: dict, candidates: list) -> str:
    # BEGIN SOLUTION
    lines = [f"Incoming: {one_line(incoming)} | from {incoming['source_system']}", "", "Candidates:"]
    for label, rid, prob in candidates:
        r = R_BY_ID[rid]
        known = sorted(s for s in SYSTEMS if r[f"{s}_id"])
        ctx = "last seen: registry" + (f"; known to: {', '.join(known)}" if known else "")
        lines.append(f"  {label}) id {rid} {one_line(r)} | model probability {prob:.3f} | {ctx}")
    lines += ["", "Return JSON: {decision: match|new|unsure, candidate_id, confidence, evidence[]}"]
    return "\n".join(lines)
    # END SOLUTION


prompt = render(INCOMING, CANDIDATES)
prompt_lines = prompt.splitlines() if prompt else None
if prompt:
    print(prompt)

# %%
check("the prompt, line by line", prompt_lines, "prompt_lines",
      hint="compare one line at a time; MM/DD/YYYY, '-' for missing, 3 decimals, known-to sorted")

# %% [markdown]
# This is, character for character, the text the course app sends for this row (`ss explain b2-0111` prints it).
# Two simplifications, both because this row doesn't need them:
#
# - The app adds a `warning: …` to a candidate the generation guard capped (a parent and child can look alike).
#   No candidate here is capped.
# - With RAG on (exercise 13), the app adds two more sections before the last line: **Precedents** (similar past
#   decisions by reviewers) and **Admissions office rules**.
#
# Look at what the model is **not** told: the answer key. It sees what a reviewer would see, nothing more.

# %% [markdown]
# ## Step 2 · Get the JSON out of the reply
#
# The system text says "JSON only". Models don't always listen. Here are seven replies we might get for Rebecca.
# Read them before you go on: which ones would you accept?

# %%
CANNED = [
    'Sure! Rebecca Harris looks like a new applicant to me.',
    '{"decision": "new", "candidate_id": null, "confidence": 0.9, "evidence": ["different last name"],}',
    '{"decision": "match", "candidate_id": "r-0999", "confidence": 0.95, "evidence": ["same birth date"]}',
    '{"decision": "match", "confidence": 0.9, "evidence": ["same first name and birth date"]}',
    '{"decision": "probably new", "candidate_id": null, "confidence": 0.7, "evidence": []}',
    '{"decision": "new", "candidate_id": null, "confidence": 1.3, "evidence": ["different last name"]}',
    'Here is my answer:\n```json\n{"decision": "new", "candidate_id": null, "confidence": 0.86,\n'
    ' "evidence": ["same first name, other last name (Harris vs Schmidt)", "different program"]}\n```',
]
for i, text in enumerate(CANNED):
    print(f"[{i}] {text}\n")

# %% [markdown]
# The app is forgiving about **where** the JSON is, and strict about **what** it says.
# It takes the text from the first `{` to the last `}` (a regular expression, `re.S` so `.` crosses newlines),
# then parses it with `json.loads`.
#
# **TODO:** write `extract_json(text)`. Return a pair `(obj, error)`:
# - no `{…}` in the text → `(None, "no JSON object in the reply")`
# - `json.loads` fails → `(None, "not valid JSON: <the error's .msg>")`
# - else → `(obj, None)`

# %%
def extract_json(text: str):
    # BEGIN SOLUTION
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, "no JSON object in the reply"
    try:
        return json.loads(m.group(0)), None
    except json.JSONDecodeError as e:
        return None, f"not valid JSON: {e.msg}"
    # END SOLUTION


extracted = [extract_json(t) for t in CANNED]
if all(x is not None for x in extracted):
    for i, (obj, err) in enumerate(extracted):
        print(f"[{i}] {err or obj}")

# %% [markdown]
# Two replies fail here: [0] has no braces at all, [1] has a trailing comma (legal in Python, not in JSON).
# Reply [6] passes: the prose and the code fence around it are ignored.

# %% [markdown]
# ## Step 3 · The schema, in plain Python
#
# Parsed is not valid. The course app describes a valid answer with a Pydantic model (`JudgeAnswer`).
# Here are its rules, which you will write by hand:
#
# | Key | Rule |
# |---|---|
# | `decision` | required; one of `match`, `new`, `unsure` |
# | `confidence` | required; a number from 0 to 1 (`True` and `"0.9"` are not numbers here) |
# | `candidate_id` | optional; text or `null` |
# | `evidence` | optional; a list of at most 8 strings |
# | (together) | `decision` `match` needs a `candidate_id` |
# | (against the prompt) | a `match` must name a candidate we **showed**: its id, or its label (`A`, `B`, `C`) |
#
# Why `True` and `"0.9"` fail: Pydantic's default (lax) mode would quietly turn `true` into confidence 1.0
# and the text `"0.9"` into 0.9. The app switches that off (`strict=True` on `confidence`): a model that writes
# them is not following the format, and turning confusion into "100% sure" is the unsafe direction.
# So they are errors here too, and the app retries. None of the seven replies below depends on it.
#
# The last rule is the one a schema alone can't express: it depends on the question that was asked.
# `r-0999` is a well-formed id. It is just not one of Rebecca's candidates. Linking to it would merge her
# with a stranger the model made up, or remembered from another prompt.
#
# **TODO:** write `schema_errors(obj, shown)`. Return a list of error strings (empty = valid). Your wording is
# up to you; only "valid or not" is checked. Check the field rules first; check the two "together" rules only if
# the fields are fine (that is the order Pydantic uses too).

# %%
ALLOWED = {"match", "new", "unsure"}


def schema_errors(obj, shown: dict) -> list:
    # BEGIN SOLUTION
    if not isinstance(obj, dict):
        return ["the answer must be a JSON object"]
    errors = []
    if obj.get("decision") not in ALLOWED:
        errors.append(f"decision: must be one of match, new, unsure (got {obj.get('decision')!r})")
    conf = obj.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        errors.append(f"confidence: must be a number from 0 to 1 (got {conf!r})")
    cid = obj.get("candidate_id")
    if cid is not None and not isinstance(cid, str):
        errors.append(f"candidate_id: must be text or null (got {cid!r})")
    ev = obj.get("evidence", [])
    if not isinstance(ev, list) or len(ev) > 8 or not all(isinstance(x, str) for x in ev):
        errors.append("evidence: must be a list of at most 8 strings")
    if errors:
        return errors
    if obj["decision"] == "match" and not cid:
        return ["decision 'match' requires candidate_id"]
    if obj["decision"] == "match" and cid not in shown and cid not in shown.values():
        return [f"candidate_id {cid!r} is not one of {sorted(shown.values())}"]
    return []
    # END SOLUTION


def validate(text: str, shown: dict):
    """Given. One reply → {"valid", "answer", "errors"}. A label (A, B, C) becomes its record id."""
    parsed = extract_json(text)
    if parsed is None:
        return None                                  # extract_json not written yet
    obj, error = parsed
    if error:
        return {"valid": False, "answer": None, "errors": [error]}
    errors = schema_errors(obj, shown)
    if errors is None:
        return None                                  # schema_errors not written yet
    if errors:
        return {"valid": False, "answer": None, "errors": errors}
    cid = shown.get(obj.get("candidate_id"), obj.get("candidate_id"))
    answer = {"decision": obj["decision"], "candidate_id": cid, "confidence": float(obj["confidence"]),
              "evidence": obj.get("evidence", [])}
    return {"valid": True, "answer": answer, "errors": []}


results = [validate(t, SHOWN) for t in CANNED]
if all(r is not None for r in results):
    display(pd.DataFrame([{"reply": i, "valid": r["valid"], "why": "; ".join(r["errors"]) or "-"}
                          for i, r in enumerate(results)]))
    verdicts = [{"valid": r["valid"], "decision": r["answer"]["decision"] if r["valid"] else None,
                 "candidate_id": r["answer"]["candidate_id"] if r["valid"] else None} for r in results]
else:
    verdicts = None

# %%
check("which replies are valid", verdicts, "verdicts",
      hint="exactly one reply is valid; check the field rules, then match needs a candidate we showed")

# %% [markdown]
# One valid answer out of seven. Each invalid one breaks exactly one rule. The course test suite runs the same
# seven replies through the app's real Pydantic validation and checks that it agrees with yours on every one.
#
# One more case. A model answers with the **label** it saw, `"A"`, instead of the id. That is a fair answer:
# `A` was in the prompt. `validate` turns it into the id. Run the cell.

# %%
_r = validate('{"decision": "match", "candidate_id": "A", "confidence": 0.9}', SHOWN)
label_answer = _r["answer"]["candidate_id"] if _r and _r["valid"] else (_r and "invalid")
label_answer

# %%
check("a label is a candidate we showed", label_answer, "label_answer", hint="accept a key of `shown` too")

# %% [markdown]
# Notice what validation does **not** check: whether the answer is right. A well-formed `match` on `A`
# (Rebecca Schmidt) passes. 🔑 The answer key says Rebecca Harris is a new applicant, so that would be a false merge.
# Validation keeps out nonsense; the confidence bar, the guards and review by a person keep out wrong answers.

# %% [markdown]
# ## Step 4 · Retry once, then "unsure"
#
# A rejected reply gets **one** more chance. The retry sends the same prompt plus the reason:
#
# ```
# <prompt>
#
# Your previous reply was rejected: <first error>
# Reply with valid JSON only.
# ```
#
# Then:
# - a valid reply → keep it, and **save** it in `CACHE` (in the app, a file per prompt: the same prompt is never
#   paid for twice);
# - two invalid replies → return the safe answer, and save **nothing**:
#   `{"decision": "unsure", "candidate_id": None, "confidence": 0.0, "evidence": ["no valid answer after retries: <last error>"]}`
#
# `replies` stands in for the model: each call takes the next string from it. The course app's judge page uses the
# same budget (`max_retries=1`); `ss eval` allows 3.
#
# **TODO:** write `judge_with_retry(key, replies, prompt, shown, max_retries=1)`. Return `(answer, calls)`.
# `calls` is how many replies you used. Save a valid answer as `CACHE[key] = answer`.

# %%
CACHE: dict = {}
SENT: list = []    # every text we "send" to the model, to look at afterwards


def judge_with_retry(key: str, replies: list, prompt: str, shown: dict, max_retries: int = 1):
    # BEGIN SOLUTION
    replies = iter(replies)
    last_error = ""
    for attempt in range(max_retries + 1):
        text = prompt if not last_error else (
            f"{prompt}\n\nYour previous reply was rejected: {last_error}\nReply with valid JSON only.")
        SENT.append(text)
        result = validate(next(replies), shown)
        if result["valid"]:
            CACHE[key] = result["answer"]
            return result["answer"], attempt + 1
        last_error = result["errors"][0]
    return ({"decision": "unsure", "candidate_id": None, "confidence": 0.0,
             "evidence": [f"no valid answer after retries: {last_error}"]}, max_retries + 1)
    # END SOLUTION


SCENARIOS = {
    "valid at once": [CANNED[6]],
    "bad JSON, then valid": [CANNED[1], CANNED[6]],
    "unknown candidate, then no candidate": [CANNED[2], CANNED[3]],
    "prose, bad decision, (valid, never asked)": [CANNED[0], CANNED[4], CANNED[6]],
}
outcomes = {}
for name, replies in SCENARIOS.items():
    got = judge_with_retry(name, replies, prompt or "", SHOWN)
    if got is None:
        outcomes = None
        break
    answer, calls = got
    outcomes[name] = {"decision": answer["decision"], "candidate_id": answer["candidate_id"], "calls": calls,
                      "saved": name in CACHE}
    print(f"{name:<44} → {answer['decision']:<7} after {calls} call(s)   saved: {name in CACHE}")
saved = sorted(CACHE) if outcomes else None

# %%
check("what each conversation ends with", outcomes, "outcomes",
      hint="at most max_retries + 1 calls; only a valid answer goes into CACHE")
check("what was saved", saved, "saved")

# %% [markdown]
# Look at the last conversation: the third reply was valid, and it was never asked for. The budget is part of the
# design: a model that fails twice on the same prompt is telling you something about the prompt or the row.
#
# Here is the retry text the third conversation sent. Run the cell.

# %%
if outcomes:
    print(SENT[4][-160:])

# %% [markdown]
# Now prove the promise: **everything in `CACHE` passes validation**, and neither "unsure" was saved. Run the cell.

# %%
if outcomes:
    for name, answer in CACHE.items():
        again = validate(json.dumps(answer), SHOWN)
        print(f"{name:<24} valid: {again['valid']}  {answer['decision']} ({answer['confidence']})")
    print("unsure answers saved:", [n for n, o in outcomes.items() if o["decision"] == "unsure" and o["saved"]])

# %% [markdown]
# Why not save the "unsure" too? It is valid JSON, but it is **our** answer, not the model's. Saved under the
# prompt's key, it would look like a real verdict next time, and the row would never be asked again.
# Unsaved, a later run (maybe after a prompt fix) tries the model again. Meanwhile "unsure" sends the row to review:
# a person decides, and the registry is untouched.

# %% [markdown]
# ## Optional · Try a real model, on your machine
#
# Everything above ran offline. If you want to see a real model's replies, two local options.
# Skip this section freely; nothing later depends on it.
#
# **Ollama (no key, nothing leaves your computer).** Install it from ollama.com, then in a terminal:
# `ollama pull llama3.1`. In a new cell:
#
# ```python
# import urllib.request
# body = {"model": "llama3.1", "stream": False, "format": "json",
#         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
# req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
#                              {"Content-Type": "application/json"})
# reply = json.load(urllib.request.urlopen(req, timeout=120))["message"]["content"]
# print(reply)
# print(validate(reply, SHOWN))
# ```
#
# **The course repo, with a hosted model.** Put the key in your shell, never in a notebook:
# `export ANTHROPIC_API_KEY=…` (or `OPENAI_API_KEY`), then `ss match llm --batch 2 --llm anthropic`.
# For Ollama: `ss match llm --batch 2 --llm ollama`. Same prompt, same validation, same retry, same "unsure".
# These are synthetic applicants; with real ones, the data-protection rules (FERPA) decide whether a hosted
# model may see them at all.

# %% [markdown]
# **Think:** the app saves an answer in a file named after the prompt. On a cache hit it reads the file back with
# `JudgeAnswer.model_validate_json` only (`llm/judge.py`, lines 114 to 116): the schema is checked, `check_against`
# is **not**. Suppose reply [2], the `match` on `r-0999`, had been saved for Rebecca's prompt. What happens the next
# time her row reaches the judge, and which wall from this notebook is no longer standing?
