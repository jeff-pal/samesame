"""samesame: applicant entity resolution, from exact matching to an LLM judge with RAG.

Read the modules in this order to follow the pipeline:

1. generator.py      Phase 0: synthetic registry, applicants and damaged source batches
2. models.py         the records and decisions every stage passes around
3. normalize.py      stage 1, standardize
4. blocking.py       stage 2, block (find candidate pairs)
5. features.py       stage 3, compare (similarity features per pair)
6. matchers/         stages 4-5, score and decide (exact, fuzzy rules, Fellegi-Sunter, Splink, LLM judge, RAG)
7. llm/              the LLM judge: prompt, structured output, providers, cache, retries, cost
8. rag/              embeddings and the precedent store the judge retrieves from
9. review.py         stage 6, human review; every decision becomes a precedent and a golden label
10. evaluate.py      the eval harness: metrics, errors by damage type, CI gate
"""

__version__ = "0.1.0"
