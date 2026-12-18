"""Stage 2: CAP major-topic labels with classla/ParlaCAP-Topic-Classifier (Hugging Face).

The model is downloaded on the first run (into the configured cache folder) and run locally.
One window per unit: the text alone (the model was trained on single speeches, without titles),
truncated to the model's 512 tokens. All 22 class probabilities are saved, sorted.
Resumable: units already labelled with the same model are skipped.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from tind.io import read_jsonl, write_json, write_jsonl
from tind.schemas import LabelInfo, TaxonomyLabels, Unit

logger = logging.getLogger(__name__)

TAXONOMY = "cap"


@dataclass
class CAPConfig:
    model: str
    revision: str | None
    max_length: int
    batch_size: int
    device: str              # auto | cuda | cuda:N | cpu
    top_k: int
    min_confidence: float    # below this the prediction is uncertain ("Mix" in the model card)


def probs_to_labels(unit_id: str, model: str, probs: list[float], id2label: dict[int, str]) -> TaxonomyLabels:
    pairs = sorted(((id2label[i], float(p)) for i, p in enumerate(probs)), key=lambda x: -x[1])
    return TaxonomyLabels(
        unit_id=unit_id, taxonomy=TAXONOMY, model=model, labels=pairs,
        details=[LabelInfo(label=label, score=score, description=label) for label, score in pairs],
    )


def select_labels(rec: TaxonomyLabels, top_k: int, min_confidence: float = 0.0) -> list[LabelInfo]:
    """Top-k labels, best first; empty if the best one is below min_confidence (an uncertain unit)."""
    if not rec.details or rec.details[0].score < min_confidence:
        return []
    return rec.details[:top_k]


class CAPClassifier:
    """Loads the model once (downloading it on first use) and classifies batches of texts."""

    def __init__(self, cfg: CAPConfig, cache_dir: Path | None = None, token: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        device = cfg.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        kwargs = {"cache_dir": str(cache_dir) if cache_dir else None, "revision": cfg.revision, "token": token}
        logger.info("loading %s (downloaded on first use into %s) on %s", cfg.model, cache_dir, device)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, **kwargs)
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg.model, **kwargs).to(device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.commit = getattr(self.model.config, "_commit_hash", None) or _cached_commit(cfg, cache_dir)
        self.max_length = cfg.max_length

    def n_tokens(self, text: str) -> int:
        # Only to report truncation; verbose=False silences the "longer than 512" warning.
        return len(self.tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])

    def predict(self, texts: list[str]) -> list[list[float]]:
        enc = self.tokenizer(texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        return self.torch.softmax(logits.float(), dim=-1).cpu().tolist()


def _cached_commit(cfg: CAPConfig, cache_dir: Path | None) -> str | None:
    """Commit of the downloaded model: the snapshot folder name in the Hugging Face cache."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(cfg.model, "config.json", cache_dir=str(cache_dir) if cache_dir else None,
                                  revision=cfg.revision)
    return Path(path).parent.name if isinstance(path, str) else None


def run_cap(units: list[Unit], clf: CAPClassifier, cfg: CAPConfig, labels_dir: Path, input_path: Path) -> dict[str, int]:
    out_path = labels_dir / f"{TAXONOMY}.jsonl"
    meta_path = labels_dir / f"{TAXONOMY}.meta.json"
    existing: dict[str, TaxonomyLabels] = {}
    if out_path.exists():
        existing = {r.unit_id: r for r in read_jsonl(out_path, TaxonomyLabels)}
        write_jsonl(out_path, existing.values())  # drop a line truncated by a hard kill before appending
    done = {uid for uid, r in existing.items() if r.status == "ok" and r.model == cfg.model}
    todo = [u for u in units if u.unit_id not in done]
    logger.info("cap: %d units, %d already labelled, %d to do", len(units), len(units) - len(todo), len(todo))

    lengths = {u.unit_id: clf.n_tokens(u.text) for u in units}
    todo.sort(key=lambda u: lengths[u.unit_id])  # similar lengths in a batch: less padding
    labels_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out:
        for start in range(0, len(todo), cfg.batch_size):
            batch = todo[start:start + cfg.batch_size]
            try:
                probs = clf.predict([u.text for u in batch])
                recs = [probs_to_labels(u.unit_id, cfg.model, p, clf.id2label) for u, p in zip(batch, probs)]
            except Exception as exc:  # noqa: BLE001 - recorded as errors, retried on the next run
                logger.warning("batch starting at %s failed: %s: %s", batch[0].unit_id, type(exc).__name__, exc)
                recs = [TaxonomyLabels(unit_id=u.unit_id, taxonomy=TAXONOMY, model=cfg.model, labels=[],
                                       status="error", error=f"{type(exc).__name__}: {exc}") for u in batch]
            for rec in recs:
                out.write(rec.model_dump_json() + "\n")
                existing[rec.unit_id] = rec
            out.flush()
            logger.info("%d/%d done", min(start + cfg.batch_size, len(todo)), len(todo))

    order = {u.unit_id: i for i, u in enumerate(units)}
    ordered = sorted(existing.values(), key=lambda r: (order.get(r.unit_id, len(order)), r.unit_id))
    write_jsonl(out_path, ordered)

    counts: dict[str, int] = {}
    for r in ordered:
        counts[r.status] = counts.get(r.status, 0) + 1
    ok = [r for r in ordered if r.status == "ok"]
    write_json(meta_path, {
        "taxonomy": TAXONOMY,
        "input": str(input_path),
        "params": asdict(cfg),
        "model_commit": clf.commit,
        "device": clf.device,
        "status_counts": counts,
        "units_truncated": sum(1 for u in units if lengths[u.unit_id] > cfg.max_length),
        "units_below_min_confidence": sum(1 for r in ok if r.details[0].score < cfg.min_confidence),
        "date": datetime.now().isoformat(timespec="seconds"),
    })
    if counts.get("error"):
        logger.warning("%d units failed; rerun to retry them", counts["error"])
    return counts
