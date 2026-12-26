"""Convert MAST-Data (MAD_full_dataset.json) to traces.jsonl: {id, text, labels[]}.

Source fields:
  trace.trajectory   the trace text (str)
  mast_annotation    the failure modes: {"1.1": 0 | 1 | null, ... "3.3": ...}
  trace.key + index  the only unique id; trace_id restarts in each configuration

Records whose annotation is all null were never annotated. They are skipped,
because labels=[] would claim that they have no failures.
"""

import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "mcemri/MAST-Data"
REVISION = "95118ac951421753cf1deb87ddea3b01e693c41b"
FILENAME = "MAD_full_dataset.json"
OUTPUT = Path(__file__).with_name("traces.jsonl")

FAILURE_MODES = (
    "1.1", "1.2", "1.3", "1.4", "1.5",
    "2.1", "2.2", "2.3", "2.4", "2.5", "2.6",
    "3.1", "3.2", "3.3",
)  # fmt: skip


def parse_labels(annotation):
    """Return the codes marked 1, or None when the record was never annotated."""
    if set(annotation) != set(FAILURE_MODES):
        raise ValueError(f"unexpected failure modes: {sorted(annotation)}")
    values = [annotation[code] for code in FAILURE_MODES]
    if all(value is None for value in values):
        return None
    if any(type(value) is not int or value not in (0, 1) for value in values):
        raise ValueError(f"invalid annotation values: {values}")
    return [code for code in FAILURE_MODES if annotation[code]]


def parse_record(record):
    trace = record["trace"]
    trace_id = f"{trace['key']}:{trace['index']}"
    text = trace["trajectory"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{trace_id}: trajectory is missing or blank")
    try:
        labels = parse_labels(record["mast_annotation"])
    except ValueError as error:
        raise ValueError(f"{trace_id}: {error}") from error
    return {"id": trace_id, "text": text, "labels": labels}


def convert(source, output):
    """Write the annotated records to output and return the ids that were skipped."""
    rows = [parse_record(r) for r in json.loads(Path(source).read_text(encoding="utf-8"))]
    seen = set()
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"{row['id']}: duplicate id")
        seen.add(row["id"])

    partial = output.with_name(output.name + ".partial")
    with partial.open("w", encoding="utf-8") as file:
        for row in rows:
            if row["labels"] is not None:
                file.write(json.dumps(row) + "\n")
    os.replace(partial, output)
    return [row["id"] for row in rows if row["labels"] is None]


def main():
    source = hf_hub_download(REPO, FILENAME, repo_type="dataset", revision=REVISION)
    skipped = convert(source, OUTPUT)
    print(f"wrote {OUTPUT}")
    print(f"skipped {len(skipped)} unannotated: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
