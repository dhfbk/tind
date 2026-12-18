"""Stage 4: build topic pairs for equivalence annotation and sync the annotation workbooks.

The annotation workbooks are the state: every row carries its pair_id and all metadata in
hidden columns, so a sync can be rerun at any time. Existing rows are never moved or
rewritten (only their status changes); new pairs are appended at the end as a shuffled block.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import product
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from tind.schemas import Pair

logger = logging.getLogger(__name__)

NO_TOPIC = "[nessun topic]"
LABELS = ["EQ", "A_IN_B", "B_IN_A", "UNRELATED"]
OBSOLETE = "OBSOLETA"
SIMILAR_PREFIX = "DA VERIFICARE: simile a "

UNIT_META = [
    "legislature", "year", "date", "sitting", "agenda_item_id", "agenda_item", "phase",
    "speaker", "speaker_id", "group", "government_role", "n_turns",
]
INPUT_ALIASES = {
    "topic-2": "topic_2", "topic 2": "topic_2",
    "stance-2": "stance_2", "stance.1": "stance_2", "stance 2": "stance_2",
    "more-topics": "other_topics", "altri topic": "other_topics", "note": "notes",
}
TOPIC_COLUMNS = {"topic": 1, "topic_2": 2}

MAIN_SHEET = "Annotazione"
CONTEXT_SHEET = "Contesto"
# Fields filled in by the equivalence annotators: a row with any of them is "annotated".
ANNOTATION_FIELDS = ["Annotazione", "Contesto consultato", "Note"]
VISIBLE = ["Codice", "Topic A", "Topic B", *ANNOTATION_FIELDS, "Stato"]
HIDDEN_CORE = [
    "pair_id", "source", "batch", "added_on",
    "A: annotator", "A: unit_id", "A: slot", "A: topic",
    "B: annotator", "B: unit_id", "B: slot", "B: topic",
]
HIDDEN_META = [f"{side}: {m}" for side in "AB" for m in UNIT_META]
COLUMNS = VISIBLE + HIDDEN_CORE + HIDDEN_META

STOPWORDS = set(
    "il lo la i gli le un uno una di a da in con su per tra fra del dello della dei degli delle "
    "al allo alla ai agli alle dal dallo dalla dai dagli dalle nel nello nella nei negli nelle "
    "sul sullo sulla sui sugli sulle e ed o od che non si come anche piu più loro suo sua suoi "
    "sue questo questa questi queste quello quella è sono essere ad".split()
)


@dataclass
class PairsConfig:
    seed: int
    annotator_aliases: dict[str, str]
    equivalence_annotators: list[str]
    artificial_ratio: float
    hard_share: float
    similar_threshold: float


# --------------------------------------------------------------------------- text utilities


def clean_cell(value: object) -> str:
    """Turn a spreadsheet cell into a clean string ('16.0' -> '16', datetimes -> ISO date)."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        if value.is_integer():
            return str(int(value))
    s = str(value).strip()
    if re.fullmatch(r"-?\d+\.0", s):
        s = s[:-2]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2} 00:00:00", s):
        s = s[:10]
    return s


def normalize_topic(topic: str) -> str:
    """Normalization used for identity: case, quotes, whitespace and edge punctuation ignored."""
    t = unicodedata.normalize("NFKC", topic).lower()
    t = re.sub(r"[‘’`´]", "'", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t.strip(" .;:,\"'«»“”")


def is_no_topic(topic: str) -> bool:
    """'[nessun topic]', tolerant of case, spacing and missing brackets."""
    return normalize_topic(topic).strip("[]() ") == "nessun topic"


def content_tokens(topic: str) -> set[str]:
    """Crude content-word stems (5-char prefixes) for lexical similarity."""
    tokens = re.findall(r"\w+", normalize_topic(topic))
    return {t[:5] for t in tokens if len(t) >= 3 and t not in STOPWORDS}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def annotator_from_path(path: Path, aliases: dict[str, str]) -> str:
    """'v2-hida.xlsx' -> 'hida' -> alias 'ida'. The version prefix is dropped so hashes survive new versions."""
    stem = path.stem.lower().strip()
    stem = re.sub(r"^v\d+[-_ ]+", "", stem)
    stem = re.sub(r"[-_ ]+v\d+$", "", stem)
    return aliases.get(stem, stem)


# --------------------------------------------------------------------------- data model


@dataclass(frozen=True)
class Endpoint:
    """One topic written by one annotator for one unit."""

    annotator: str
    unit_id: str
    slot: int
    topic: str

    @property
    def key(self) -> str:
        return f"{self.annotator}|{self.unit_id}|{normalize_topic(self.topic)}"


def make_pair_id(e1: Endpoint, e2: Endpoint) -> str:
    """Order-independent: the same two topics always give the same id, whatever the input order."""
    k1, k2 = sorted([e1.key, e2.key])
    return hashlib.sha1(f"{k1}||{k2}".encode()).hexdigest()[:16]


def orient(e1: Endpoint, e2: Endpoint, pair_id: str) -> tuple[Endpoint, Endpoint]:
    """Random but deterministic A/B order, derived from the pair id."""
    first, second = sorted([e1, e2], key=lambda e: e.key)
    return (first, second) if int(pair_id, 16) % 2 == 0 else (second, first)


@dataclass
class PairRecord:
    pair_id: str
    source: str
    a: Endpoint
    b: Endpoint
    batch: int = 0
    added_on: str = ""
    code: str = ""

    @classmethod
    def new(cls, e1: Endpoint, e2: Endpoint, source: str) -> PairRecord:
        pid = make_pair_id(e1, e2)
        a, b = orient(e1, e2, pid)
        return cls(pair_id=pid, source=source, a=a, b=b)

    def to_schema(self) -> Pair:
        return Pair(
            pair_id=self.pair_id, topic_a=self.a.topic, topic_b=self.b.topic, source=self.source,
            unit_a=self.a.unit_id, unit_b=self.b.unit_id,
            annotator_a=self.a.annotator, annotator_b=self.b.annotator,
        )


@dataclass
class TopicAnnotations:
    """The content of one topic annotator's workbook."""

    annotator: str
    path: Path
    status: dict[str, str] = field(default_factory=dict)  # unit_id -> annotated | no_topic | missing
    endpoints: dict[str, list[Endpoint]] = field(default_factory=dict)
    units: dict[str, dict[str, str]] = field(default_factory=dict)  # unit_id -> metadata + text


# --------------------------------------------------------------------------- reading inputs


def read_topic_annotations(path: Path, annotator: str) -> TopicAnnotations:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [INPUT_ALIASES.get(clean_cell(h).lower(), clean_cell(h).lower()) for h in next(rows)]
    for required in ["unit_id", "topic", "text"]:
        if required not in header:
            raise ValueError(f"{path}: missing column '{required}'")
    data = TopicAnnotations(annotator=annotator, path=path)
    for raw in rows:
        row = {h: clean_cell(v) for h, v in zip(header, raw) if h}
        uid = row.get("unit_id", "")
        if not uid:
            continue
        if uid in data.status:
            logger.warning("%s: duplicate unit_id %s, keeping the first row", path.name, uid)
            continue
        data.units[uid] = {m: row.get(m, "") for m in [*UNIT_META, "text"]}
        topics = [(slot, row.get(col, "")) for col, slot in TOPIC_COLUMNS.items()]
        first = topics[0][1]
        if not first:
            data.status[uid] = "missing"
            if topics[1][1]:
                logger.warning("%s: unit %s has topic_2 but no topic; treated as not annotated", path.name, uid)
            continue
        if is_no_topic(first):
            data.status[uid] = "no_topic"
            if topics[1][1]:
                logger.warning("%s: unit %s is '%s' but has topic_2; topic_2 ignored", path.name, uid, NO_TOPIC)
            continue
        data.status[uid] = "annotated"
        seen: set[str] = set()
        endpoints = []
        for slot, text in topics:
            if not text:
                continue
            ep = Endpoint(annotator, uid, slot, re.sub(r"\s+", " ", text).strip())
            if ep.key in seen:
                logger.warning("%s: unit %s has the same topic twice; counted once", path.name, uid)
                continue
            seen.add(ep.key)
            endpoints.append(ep)
        data.endpoints[uid] = endpoints
    wb.close()
    return data


def merge_unit_metadata(sources: list[TopicAnnotations]) -> dict[str, dict[str, str]]:
    """Unit metadata from the first file that has the unit; differences between files are reported."""
    units: dict[str, dict[str, str]] = {}
    origin: dict[str, str] = {}
    for src in sources:
        for uid, meta in src.units.items():
            if uid not in units:
                units[uid], origin[uid] = meta, src.annotator
                continue
            diffs = [k for k in meta if meta[k] != units[uid][k]]
            if diffs:
                logger.warning("unit %s: metadata differ between %s and %s in %s (using %s)",
                               uid, origin[uid], src.annotator, diffs, origin[uid])
    all_ids = [set(s.units) for s in sources]
    for src, ids in zip(sources, all_ids):
        others = set().union(*(i for i in all_ids if i is not ids))
        only_here = ids - others
        if only_here:
            logger.warning("%d units only in %s: %s", len(only_here), src.path.name, sorted(only_here)[:5])
    return units


def aligned_pairs(sources: list[TopicAnnotations]) -> dict[str, PairRecord]:
    """Cartesian product of the topics of every two annotators, for units annotated by both."""
    pairs: dict[str, PairRecord] = {}
    for s1, s2 in [(s1, s2) for i, s1 in enumerate(sources) for s2 in sources[i + 1:]]:
        for uid in sorted(set(s1.endpoints) & set(s2.endpoints)):
            for e1, e2 in product(s1.endpoints[uid], s2.endpoints[uid]):
                rec = PairRecord.new(e1, e2, "aligned")
                pairs[rec.pair_id] = rec
    return pairs


# --------------------------------------------------------------------------- artificial pairs


def agenda_key(meta: dict[str, str]) -> tuple[str, ...] | None:
    """agenda_item_id (e.g. 'tit00040') is only unique within a sitting."""
    key = (meta.get("legislature", ""), meta.get("date", ""), meta.get("sitting", ""), meta.get("agenda_item_id", ""))
    return key if all(key) else None


def artificial_pairs(
    anchors: list[Endpoint],
    pool: list[Endpoint],
    units: dict[str, dict[str, str]],
    exclude: set[str],
    n_total: int,
    hard_share: float,
    rng: random.Random,
) -> list[PairRecord]:
    """Cross-unit, cross-annotator pairs: hard ones first (same agenda item, then lexical
    neighbours), then random ones. Each anchor is a topic from the new aligned pairs."""
    if n_total <= 0 or not anchors:
        return []
    n_hard = round(n_total * hard_share)
    candidates: list[tuple[int, float, str, Endpoint, Endpoint, str]] = []
    cross: list[tuple[Endpoint, Endpoint]] = []
    tokens = {e.key: content_tokens(e.topic) for e in [*anchors, *pool]}
    for anchor in anchors:
        akey = agenda_key(units.get(anchor.unit_id, {}))
        for other in pool:
            if other.annotator == anchor.annotator or other.unit_id == anchor.unit_id:
                continue
            cross.append((anchor, other))
            if akey and agenda_key(units.get(other.unit_id, {})) == akey:
                candidates.append((0, 1.0, make_pair_id(anchor, other), anchor, other, "same_agenda"))
                continue
            score = jaccard(tokens[anchor.key], tokens[other.key])
            if score > 0:
                candidates.append((1, -score, make_pair_id(anchor, other), anchor, other, "lexical_neighbor"))
    candidates.sort(key=lambda c: c[:3])

    chosen: dict[str, PairRecord] = {}
    used_topics: dict[str, int] = {}
    # Spread the hard pairs: first at most one use per topic, then relax.
    for max_use in (1, 2, 10**9):
        for _, _, pid, anchor, other, source in candidates:
            if len(chosen) >= n_hard:
                break
            if pid in chosen or pid in exclude:
                continue
            if used_topics.get(anchor.key, 0) >= max_use or used_topics.get(other.key, 0) >= max_use:
                continue
            chosen[pid] = PairRecord.new(anchor, other, source)
            used_topics[anchor.key] = used_topics.get(anchor.key, 0) + 1
            used_topics[other.key] = used_topics.get(other.key, 0) + 1
    if len(chosen) < n_hard:
        logger.info("only %d hard pairs available (wanted %d); filling with random pairs", len(chosen), n_hard)

    rest = [(a, o) for a, o in cross if make_pair_id(a, o) not in chosen and make_pair_id(a, o) not in exclude]
    rng.shuffle(rest)
    for anchor, other in rest:
        if len(chosen) >= n_total:
            break
        pid = make_pair_id(anchor, other)
        if pid not in chosen:
            chosen[pid] = PairRecord.new(anchor, other, "random")
    return list(chosen.values())


# --------------------------------------------------------------------------- annotation workbooks


@dataclass
class AnnotationSheet:
    annotator: str
    path: Path
    rows: list[dict[str, str]] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)


def record_from_row(row: dict[str, str]) -> PairRecord:
    def endpoint(side: str) -> Endpoint:
        return Endpoint(row[f"{side}: annotator"], row[f"{side}: unit_id"],
                        int(row[f"{side}: slot"] or 0), row[f"{side}: topic"])

    return PairRecord(
        pair_id=row["pair_id"], source=row["source"], a=endpoint("A"), b=endpoint("B"),
        batch=int(row["batch"] or 0), added_on=row["added_on"], code=row["Codice"],
    )


def read_annotation_sheet(path: Path, annotator: str) -> AnnotationSheet:
    wb = load_workbook(path, data_only=True)
    ws = wb[MAIN_SHEET] if MAIN_SHEET in wb.sheetnames else wb.worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [clean_cell(h) for h in next(rows)]
    missing = [c for c in VISIBLE + HIDDEN_CORE if c not in header]
    if missing:
        raise ValueError(f"{path}: not an annotation workbook, missing columns {missing}")
    sheet = AnnotationSheet(annotator, path, extra_columns=[h for h in header if h and h not in COLUMNS])
    if sheet.extra_columns:
        logger.info("%s: keeping extra columns %s", path.name, sheet.extra_columns)
    for raw in rows:
        row = {h: clean_cell(v) for h, v in zip(header, raw) if h}
        if not row.get("pair_id"):
            if any(row.get(f) for f in ANNOTATION_FIELDS):
                logger.warning("%s: a row without pair_id has annotations and will be lost: %s", path.name, row)
            continue
        label = row.get("Annotazione", "")
        if label and label not in LABELS:
            logger.warning("%s: %s has an unknown label '%s'", path.name, row.get("Codice"), label)
        sheet.rows.append(row)
    wb.close()
    return sheet


def is_annotated(row: dict[str, str]) -> bool:
    return any(row.get(f) for f in ANNOTATION_FIELDS)


def row_for(rec: PairRecord, units: dict[str, dict[str, str]], status: str = "") -> dict[str, str]:
    row = {c: "" for c in COLUMNS}
    row.update({
        "Codice": rec.code, "Topic A": rec.a.topic, "Topic B": rec.b.topic, "Stato": status,
        "pair_id": rec.pair_id, "source": rec.source, "batch": str(rec.batch), "added_on": rec.added_on,
    })
    for side, ep in (("A", rec.a), ("B", rec.b)):
        row.update({f"{side}: annotator": ep.annotator, f"{side}: unit_id": ep.unit_id,
                    f"{side}: slot": str(ep.slot), f"{side}: topic": ep.topic})
    refresh_metadata(row, units)
    return row


def refresh_metadata(row: dict[str, str], units: dict[str, dict[str, str]]) -> None:
    for side in "AB":
        meta = units.get(row[f"{side}: unit_id"])
        if meta:
            for m in UNIT_META:
                row[f"{side}: {m}"] = meta.get(m, "")


def write_annotation_sheet(sheet: AnnotationSheet, units: dict[str, dict[str, str]]) -> None:
    columns = COLUMNS + sheet.extra_columns
    wb = Workbook()
    ws = wb.active
    ws.title = MAIN_SHEET
    ws.append(columns)
    for row in sheet.rows:
        ws.append([row.get(c, "") for c in columns])

    header_font, header_fill = Font(bold=True), PatternFill("solid", fgColor="DDDDDD")
    for cell in ws[1]:
        cell.font, cell.fill = header_font, header_fill
    ws.freeze_panes = "B2"
    widths = {"Codice": 9, "Topic A": 50, "Topic B": 50, "Annotazione": 14,
              "Contesto consultato": 12, "Note": 40, "Stato": 30}
    wrap = Alignment(wrap_text=True, vertical="top")
    for idx, name in enumerate(columns, start=1):
        letter = get_column_letter(idx)
        if name in widths:
            ws.column_dimensions[letter].width = widths[name]
        if name in ("Topic A", "Topic B", "Note", "Stato"):
            for cell in ws[letter][1:]:
                cell.alignment = wrap
    first_hidden = get_column_letter(len(VISIBLE) + 1)
    last_hidden = get_column_letter(len(COLUMNS))
    ws.column_dimensions.group(first_hidden, last_hidden, hidden=True, outline_level=1)

    last_row = max(len(sheet.rows) + 1, 2) + 500
    col = {name: get_column_letter(i) for i, name in enumerate(columns, start=1)}
    labels = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Etichetta non valida",
                            error="Usare EQ, A_IN_B, B_IN_A o UNRELATED.")
    labels.add(f"{col['Annotazione']}2:{col['Annotazione']}{last_row}")
    consulted = DataValidation(type="list", formula1='"sì"', allow_blank=True, showErrorMessage=True)
    consulted.add(f"{col['Contesto consultato']}2:{col['Contesto consultato']}{last_row}")
    ws.add_data_validation(labels)
    ws.add_data_validation(consulted)

    _write_context_sheet(wb, sheet, units)
    sheet.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = sheet.path.with_suffix(".tmp.xlsx")
    wb.save(tmp)
    tmp.replace(sheet.path)


def _write_context_sheet(wb: Workbook, sheet: AnnotationSheet, units: dict[str, dict[str, str]]) -> None:
    ws = wb.create_sheet(CONTEXT_SHEET)
    fields = [("date", "Data"), ("speaker", "Oratore"), ("group", "Gruppo"),
              ("agenda_item", "Punto all'ordine del giorno"), ("phase", "Fase"), ("text", "Testo")]
    ws.append(["Codice"] + [f"{label} {side}" for side in "AB" for _, label in fields])
    for row in sorted(sheet.rows, key=lambda r: r["Codice"]):
        values = [row["Codice"]]
        for side in "AB":
            meta = units.get(row[f"{side}: unit_id"], {})
            values += [meta.get(k, "") for k, _ in fields]
        ws.append(values)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "B2"
    wrap = Alignment(wrap_text=True, vertical="top")
    for idx in range(1, ws.max_column + 1):
        letter = get_column_letter(idx)
        is_text = ws.cell(1, idx).value.startswith("Testo")
        ws.column_dimensions[letter].width = 100 if is_text else 18
        for cell in ws[letter][1:]:
            cell.alignment = wrap


# --------------------------------------------------------------------------- sync


@dataclass
class SyncReport:
    batch: int
    units_both_annotated: int
    aligned_total: int
    new_pairs: dict[str, int]
    per_sheet: dict[str, dict[str, int]]

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _code_number(code: str) -> int:
    m = re.fullmatch(r"P(\d+)", code)
    return int(m.group(1)) if m else 0


def _similar_hint(rec: PairRecord, obsolete: list[PairRecord], threshold: float) -> str:
    """Point a new pair to an annotated obsolete pair about the same units, e.g. after a typo fix."""
    best, best_score = None, 0.0
    sides = {(rec.a.annotator, rec.a.unit_id): rec.a, (rec.b.annotator, rec.b.unit_id): rec.b}
    for old in obsolete:
        old_sides = {(old.a.annotator, old.a.unit_id): old.a, (old.b.annotator, old.b.unit_id): old.b}
        if set(old_sides) != set(sides):
            continue
        score = min(jaccard(content_tokens(sides[k].topic), content_tokens(old_sides[k].topic)) for k in sides)
        if score > best_score:
            best, best_score = old, score
    return f"{SIMILAR_PREFIX}{best.code}" if best and best_score >= threshold else ""


def sync(
    inputs: list[tuple[str, Path]],
    outputs: dict[str, Path],
    cfg: PairsConfig,
    *,
    today: str | None = None,
    write: bool = True,
    registry: Path | None = None,
) -> SyncReport:
    """Read the topic annotations, update (or create) one annotation workbook per output annotator."""
    today = today or date.today().isoformat()
    sources = [read_topic_annotations(path, name) for name, path in inputs]
    names = [s.annotator for s in sources]
    if len(set(names)) != len(names):
        raise ValueError(f"two inputs map to the same annotator: {names}")
    for s in sources:
        counts = {k: list(s.status.values()).count(k) for k in ("annotated", "no_topic", "missing")}
        logger.info("%s (%s): %s", s.annotator, s.path.name, counts)
    units = merge_unit_metadata(sources)
    current = aligned_pairs(sources)
    both = set.intersection(*(set(s.endpoints) for s in sources))
    valid_keys = {e.key for s in sources for uid in both for e in s.endpoints[uid]}
    logger.info("units annotated with topics by all: %d -> %d aligned pairs", len(both), len(current))

    # Existing state: the union of all annotation workbooks.
    sheets: dict[str, AnnotationSheet] = {}
    master: dict[str, PairRecord] = {}
    for name, path in outputs.items():
        if path.exists():
            sheets[name] = read_annotation_sheet(path, name)
            for row in sheets[name].rows:
                rec = record_from_row(row)
                if rec.pair_id in master and master[rec.pair_id].code != rec.code:
                    logger.warning("pair %s has code %s in one workbook and %s in another",
                                   rec.pair_id, master[rec.pair_id].code, rec.code)
                master.setdefault(rec.pair_id, rec)
        else:
            sheets[name] = AnnotationSheet(name, path)
            logger.info("%s does not exist: it will be created", path)

    def is_valid(rec: PairRecord) -> bool:
        if rec.source == "aligned":
            return rec.pair_id in current
        return rec.a.key in valid_keys and rec.b.key in valid_keys and rec.a.unit_id != rec.b.unit_id

    valid = {pid for pid, rec in master.items() if is_valid(rec)}

    # New pairs: aligned pairs not seen before, plus artificial pairs in proportion.
    new_aligned = [rec for pid, rec in sorted(current.items()) if pid not in master]
    batch = max((r.batch for r in master.values()), default=0) + 1
    rng = random.Random(f"{cfg.seed}|batch{batch}|" + ",".join(r.pair_id for r in new_aligned))
    anchors = sorted({e for r in new_aligned for e in (r.a, r.b)}, key=lambda e: e.key)
    pool = sorted({e for s in sources for uid in both for e in s.endpoints[uid]}, key=lambda e: e.key)
    n_artificial = round(len(new_aligned) * cfg.artificial_ratio)
    artificial = artificial_pairs(anchors, pool, units, set(master) | set(current),
                                  n_artificial, cfg.hard_share, rng)
    new = new_aligned + artificial

    # Codes are assigned in a neutral random order, so they reveal nothing about the source.
    next_code = max((_code_number(r.code) for r in master.values()), default=0) + 1
    code_order = sorted(new, key=lambda r: r.pair_id)
    rng.shuffle(code_order)
    width = max(4, len(str(next_code + len(new))))
    for i, rec in enumerate(code_order):
        rec.code, rec.batch, rec.added_on = f"P{next_code + i:0{width}d}", batch, today

    new_counts = {"aligned": len(new_aligned)}
    for rec in artificial:
        new_counts[rec.source] = new_counts.get(rec.source, 0) + 1
    logger.info("new pairs for batch %d: %s", batch, new_counts)

    # Annotated pairs that become (or are) obsolete in any workbook, for the "similar to" hint.
    obsolete_annotated = [master[pid] for pid in {
        row["pair_id"] for s in sheets.values() for row in s.rows
        if row["pair_id"] not in valid and is_annotated(row)
    }]
    hints = {rec.pair_id: _similar_hint(rec, obsolete_annotated, cfg.similar_threshold) for rec in new}

    per_sheet: dict[str, dict[str, int]] = {}
    for name, sheet in sheets.items():
        stats = {"kept": 0, "obsolete": 0, "dropped": 0, "restored": 0, "added": 0}
        kept_rows = []
        for row in sheet.rows:
            pid = row["pair_id"]
            if pid in valid:
                if row.get("Stato") == OBSOLETE:
                    row["Stato"] = ""
                    stats["restored"] += 1
                refresh_metadata(row, units)
                kept_rows.append(row)
                stats["kept"] += 1
            elif is_annotated(row):
                if row.get("Stato") != OBSOLETE:
                    logger.info("%s: %s is no longer in the topic annotations -> %s", name, row["Codice"], OBSOLETE)
                row["Stato"] = OBSOLETE
                kept_rows.append(row)
                stats["obsolete"] += 1
            else:
                stats["dropped"] += 1
        present = {row["pair_id"] for row in sheet.rows}
        # Valid pairs this workbook lacks (e.g. it was just created), then this batch's new pairs.
        missing = sorted((master[pid] for pid in valid if pid not in present), key=lambda r: (r.batch, r.code))
        block_rng = random.Random(f"{cfg.seed}|{name}|batch{batch}|{len(sheet.rows)}")
        block: list[PairRecord] = []
        for b in sorted({r.batch for r in missing}):
            part = [r for r in missing if r.batch == b]
            block_rng.shuffle(part)
            block += part
        fresh = sorted(new, key=lambda r: r.pair_id)
        block_rng.shuffle(fresh)
        block += fresh
        kept_rows += [row_for(rec, units, hints.get(rec.pair_id, "")) for rec in block]
        stats["added"] = len(block)
        sheet.rows = kept_rows
        per_sheet[name] = stats
        logger.info("%s: %s", sheet.path.name, stats)

    report = SyncReport(batch=batch if new else batch - 1, units_both_annotated=len(both),
                        aligned_total=len(current), new_pairs=new_counts, per_sheet=per_sheet)
    if write:
        for sheet in sheets.values():
            write_annotation_sheet(sheet, units)
        if registry:
            all_valid = [master[pid] for pid in valid] + new
            registry.parent.mkdir(parents=True, exist_ok=True)
            with registry.open("w", encoding="utf-8") as f:
                for rec in sorted(all_valid, key=lambda r: r.code):
                    f.write(rec.to_schema().model_dump_json() + "\n")
    return report


def backup(paths: list[Path], backup_dir: Path) -> Path:
    """Copy the inputs and the current annotation workbooks before they are touched."""
    target = backup_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    target.mkdir(parents=True, exist_ok=True)
    for p in paths:
        if p.exists():
            shutil.copy2(p, target / p.name)
    return target


def append_log(log_path: Path, report: SyncReport, cfg: PairsConfig, inputs: list[tuple[str, Path]], backup_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": cfg.seed,
        "inputs": {name: str(path) for name, path in inputs},
        "backup": str(backup_path),
        **report.as_dict(),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
