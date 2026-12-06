.PHONY: run sample evaluate test benchmark docker-run

run:
	python run.py run --calls 10000 --workers 4 --mode process

sample:
	python run.py run --input data/sample_calls.jsonl

evaluate:
	python run.py evaluate --calls 2000

test:
	PYTHONPATH=src python -m unittest discover -s tests -v

benchmark:
	python run.py run --calls 100000 --workers 4 --mode process

docker-run:
	docker build -t voice-agent-audit .
	docker run --rm voice-agent-audit
