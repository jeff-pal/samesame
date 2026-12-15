# use the project venv when it exists, so targets work without `source .venv/bin/activate`
SS := $(if $(wildcard .venv/bin/ss),.venv/bin/ss,ss)

.PHONY: setup demo test gate export bench sweep exercises clean

setup:
	python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[all]"

demo:
	$(SS) demo

test:
	pytest -q

# the gate runs on its own 300-person set in .cache/, so data/ (the course's 600-person set) is never touched
GATE_DATA := .cache/gate-data

gate:
	$(SS) generate --people 300 --batches 5 --data $(GATE_DATA) && \
	$(SS) eval --data $(GATE_DATA) --batch 2 --matchers fs,llm,llm+rag --max-false-merge-rate 0.01 --min-precision 0.99 && \
	$(SS) eval --data $(GATE_DATA) --batch 5 --matchers fs,llm,llm+rag --max-false-merge-rate 0.01 --min-precision 0.99

# the course data set as static JSON for the website, plus parity vectors for its TypeScript ports
export:
	$(SS) export-site --out ../jeffpalheta/public/data/samesame --parity ../jeffpalheta/tests/parity

bench:
	$(SS) bench

sweep:
	$(SS) sweep fs --batch 2

# rebuild the standalone exercise notebooks + data from exercises/src (maintainers only)
exercises:
	.venv/bin/python scripts/build_exercises.py

clean:
	rm -rf data .cache .pytest_cache
