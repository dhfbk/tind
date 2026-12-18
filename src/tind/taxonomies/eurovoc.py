"""Stage 2: EuroVoc labels from a Kevlar server (https://github.com/dhfbk/kevlar).

One request per unit (title + full text; the server truncates to 512 tokens). All returned labels are
saved; threshold and top-k are applied when the labels are used (`select_labels`). Resumable: units
already labelled with the same model are skipped, failed ones are retried.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from tind.io import read_jsonl, write_json, write_jsonl
from tind.schemas import LabelInfo, TaxonomyLabels, Unit

logger = logging.getLogger(__name__)

TAXONOMY = "eurovoc"


@dataclass
class EuroVocConfig:
    model: str
    threshold: float
    top_k: int
    title_field: str
    concurrency: int
    timeout: float
    max_retries: int


class KevlarError(RuntimeError):
    pass


class KevlarClient:
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 120, max_retries: int = 3):
        base = base_url.rstrip("/")
        self.url = base if base.endswith("/predict") else base + "/predict"
        self.token, self.timeout, self.max_retries = token, timeout, max_retries

    def predict(self, title: str, text: str, model: str, threshold: float) -> list[dict]:
        """Raw Kevlar output: a list of {label, score, description, mt, do}. Retries server/network errors."""
        body = json.dumps({"title": title, "text": text, "model": model, "threshold": threshold}).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Token"] = self.token
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                if not isinstance(data, list):
                    raise KevlarError(f"unexpected response: {str(data)[:200]}")
                return data
            except urllib.error.HTTPError as e:
                detail = e.read()[:300].decode("utf-8", "replace")
                if e.code < 500 or attempt == self.max_retries:  # 4xx: bad request, retrying won't help
                    raise KevlarError(f"HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.max_retries:
                    raise KevlarError(f"{type(e).__name__}: {e}") from e
            time.sleep(2 ** attempt)
        raise AssertionError("unreachable")


def to_labels(unit_id: str, model: str, raw: list[dict]) -> TaxonomyLabels:
    details = sorted(
        (LabelInfo(
            label=str(item["label"]),
            score=float(item["score"]),
            description=item.get("description") or "",
            mt_label=(item.get("mt") or {}).get("label"),
            mt_description=(item.get("mt") or {}).get("description"),
            do_label=(item.get("do") or {}).get("label"),
            do_description=(item.get("do") or {}).get("description"),
        ) for item in raw),
        key=lambda d: -d.score,
    )
    return TaxonomyLabels(unit_id=unit_id, taxonomy=TAXONOMY, model=model,
                          labels=[(d.label, d.score) for d in details], details=details)


def select_labels(rec: TaxonomyLabels, threshold: float, top_k: int) -> list[LabelInfo]:
    """The labels to use: score >= threshold, at most top_k, best first."""
    return [d for d in rec.details if d.score >= threshold][:top_k]


def title_of(unit: Unit, field: str) -> str:
    value = getattr(unit, field) or ""
    return ". ".join(p.strip() for p in value.split(" | ") if p.strip())


def run_eurovoc(units: list[Unit], client: KevlarClient, cfg: EuroVocConfig, labels_dir: Path,
                input_path: Path) -> dict[str, int]:
    out_path = labels_dir / f"{TAXONOMY}.jsonl"
    meta_path = labels_dir / f"{TAXONOMY}.meta.json"
    existing: dict[str, TaxonomyLabels] = {}
    if out_path.exists():
        existing = {r.unit_id: r for r in read_jsonl(out_path, TaxonomyLabels)}
        write_jsonl(out_path, existing.values())  # drop a line truncated by a hard kill before appending
    done = {uid for uid, r in existing.items() if r.status == "ok" and r.model == cfg.model}
    todo = [u for u in units if u.unit_id not in done]
    logger.info("eurovoc: %d units, %d already labelled, %d to do", len(units), len(units) - len(todo), len(todo))

    def job(unit: Unit) -> TaxonomyLabels:
        try:
            raw = client.predict(title_of(unit, cfg.title_field), unit.text, cfg.model, cfg.threshold)
            return to_labels(unit.unit_id, cfg.model, raw)
        except Exception as exc:  # noqa: BLE001 - recorded as an error, retried on the next run
            logger.warning("%s: %s", unit.unit_id, exc)
            return TaxonomyLabels(unit_id=unit.unit_id, taxonomy=TAXONOMY, model=cfg.model, labels=[],
                                  status="error", error=f"{type(exc).__name__}: {exc}")

    labels_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        futures = [pool.submit(job, u) for u in todo]
        try:
            for n, fut in enumerate(as_completed(futures), 1):
                rec = fut.result()
                out.write(rec.model_dump_json() + "\n")
                out.flush()
                existing[rec.unit_id] = rec
                if n % 25 == 0 or n == len(futures):
                    logger.info("%d/%d done", n, len(futures))
        except KeyboardInterrupt:
            logger.warning("interrupted: finished units are saved, rerun the same command to resume")
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    order = {u.unit_id: i for i, u in enumerate(units)}
    ordered = sorted(existing.values(), key=lambda r: (order.get(r.unit_id, len(order)), r.unit_id))
    write_jsonl(out_path, ordered)

    counts: dict[str, int] = {}
    for r in ordered:
        counts[r.status] = counts.get(r.status, 0) + 1
    above = [len(select_labels(r, cfg.threshold, cfg.top_k)) for r in ordered if r.status == "ok"]
    write_json(meta_path, {
        "taxonomy": TAXONOMY,
        "input": str(input_path),
        "params": asdict(cfg),
        "server": client.url,
        "status_counts": counts,
        "units_without_labels_above_threshold": sum(1 for n in above if n == 0),
        "date": datetime.now().isoformat(timespec="seconds"),
    })
    if counts.get("error"):
        logger.warning("%d units failed; rerun to retry them", counts["error"])
    return counts
