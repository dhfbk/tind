"""Reading and writing JSONL files and annotation workbooks."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterable, Iterator, TypeVar

from openpyxl import load_workbook
from pydantic import BaseModel

from tind.pairs import INPUT_ALIASES, UNIT_META, clean_cell
from tind.schemas import Unit

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

OPTIONAL_UNIT_FIELDS = {"phase", "group", "government_role"}


def read_units_from_workbook(path: Path) -> list[Unit]:
    """Units (metadata and text) from a topic annotation workbook, in file order.

    Only the unit columns are read: the annotation columns (topic, stance, ...) are never touched,
    so gold annotations cannot leak into anything built from these units.
    """
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [INPUT_ALIASES.get(clean_cell(h).lower(), clean_cell(h).lower()) for h in next(rows)]
    wanted = [*UNIT_META, "unit_id", "text"]
    missing = [c for c in wanted if c not in header]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    index = {c: header.index(c) for c in wanted}
    units: list[Unit] = []
    seen: set[str] = set()
    for raw in rows:
        row = {c: clean_cell(raw[i]) if i < len(raw) else "" for c, i in index.items()}
        uid = row["unit_id"]
        if not uid:
            continue
        if uid in seen:
            logger.warning("%s: duplicate unit_id %s, keeping the first row", path.name, uid)
            continue
        seen.add(uid)
        for c in OPTIONAL_UNIT_FIELDS:
            row[c] = row[c] or None
        units.append(Unit(**row))
    wb.close()
    return units


def read_jsonl(path: Path, model: type[M]) -> Iterator[M]:
    """Validated records from a JSONL file. A truncated last line (interrupted write) is skipped."""
    with path.open(encoding="utf-8") as f:
        lines = f.readlines()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            yield model.model_validate_json(line)
        except ValueError:
            if n == len(lines):
                logger.warning("%s: last line is incomplete and was skipped", path)
            else:
                raise


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    """Write records atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
    os.replace(tmp, path)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
