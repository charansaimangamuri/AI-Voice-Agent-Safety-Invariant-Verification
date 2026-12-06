"""Streaming JSONL transcript loader for external evaluation datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from .models import CallTranscript, Speaker, Turn


def load_jsonl_calls(path: str | Path) -> Iterator[CallTranscript]:
    """Lazily yield CallTranscript records from a JSON Lines file."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            turns = [
                Turn(
                    turn_id=int(t["turn_id"]),
                    speaker=Speaker(t["speaker"]),
                    text=str(t["text"]),
                    timestamp_ms=int(t["timestamp_ms"]),
                    metadata=dict(t.get("metadata", {})),
                )
                for t in payload.get("turns", [])
            ]
            yield CallTranscript(
                call_id=str(payload["call_id"]),
                agent_id=str(payload["agent_id"]),
                turns=turns,
                domain=str(payload.get("domain", "financial_services")),
                region=str(payload.get("region", "IN")),
            )
