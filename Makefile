.PHONY: run sample test benchmark docker-run

run:
	PYTHONPATH=src python -m voice_audit.cli run --calls 10000 --workers 1

sample:
	PYTHONPATH=src python -m voice_audit.cli run --input data/sample_calls.jsonl

test:
	PYTHONPATH=src python -m unittest discover -s tests -v

benchmark:
	PYTHONPATH=src python -m voice_audit.cli run --calls 100000 --workers 1

docker-run:
	docker build -t voice-agent-audit .
	docker run --rm voice-agent-audit
