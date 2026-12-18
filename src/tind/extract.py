"""Stage 3: topic extraction with an open LLM behind an OpenAI-compatible endpoint.

Resumable: every finished request is appended to predictions.jsonl as soon as it completes, and a
rerun skips the (unit, sample) pairs that already have a successful prediction with the same model
and prompt. Responses are also cached on disk, so re-running a failed parse costs nothing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

from tind.io import read_jsonl, write_json, write_jsonl
from tind.llm.client import ChatResult, GenerationParams
from tind.pairs import is_no_topic, normalize_topic
from tind.schemas import Prediction, Unit

logger = logging.getLogger(__name__)

CONDITIONS = ("none", "cap", "eurovoc", "both")
MAX_TOPICS = 2
PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")

TOPICS_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "maxItems": MAX_TOPICS,
            "items": {
                "type": "object",
                "properties": {"topic": {"type": "string"}},
                "required": ["topic"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["topics"],
    "additionalProperties": False,
}

RETRY_MESSAGE = (
    "La risposta precedente non rispetta il formato richiesto. Rispondi di nuovo solo con un oggetto "
    'JSON della forma {"topics": [{"topic": "..."}]}, con al massimo 2 topic, senza altro testo.'
)

# Parameters whose change makes earlier predictions of a run incomparable.
COMPARABLE_PARAMS = ("seed", "temperature", "sample_temperature", "top_p", "max_tokens", "response_format", "extra_body")


# --------------------------------------------------------------------------- configuration


@dataclass
class ExtractionConfig:
    seed: int
    temperature: float
    n_samples: int
    sample_temperature: float
    top_p: float
    max_tokens: int
    response_format: str
    concurrency: int
    timeout: float
    max_api_retries: int
    extra_body: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, data: dict, model: str) -> "ExtractionConfig":
        """Defaults from `extraction`, overridden by `models.<model>` if present."""
        merged = {**data.get("extraction", {}), **((data.get("models") or {}).get(model) or {})}
        known = {f.name for f in fields(cls)}
        unknown = set(merged) - known
        if unknown:
            raise ValueError(f"unknown extraction parameters: {sorted(unknown)}")
        return cls(**merged)

    def generation(self, sample_idx: int) -> GenerationParams:
        return GenerationParams(
            temperature=self.temperature if sample_idx == 0 else self.sample_temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            seed=self.seed + sample_idx,
            response_format=self.response_format,
            extra_body=self.extra_body,
        )


def model_slug(model: str) -> str:
    """'Qwen/Qwen2.5-72B-Instruct' -> 'Qwen_Qwen2.5-72B-Instruct', 'qwen4:35b-a3b' -> 'qwen4_35b-a3b'."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


def run_location(runs_dir: Path, model: str, condition: str, name: str | None = None) -> tuple[Path, str]:
    """(run folder, run_id): runs are grouped by condition, <runs_dir>/<condition>/<model or name>/.

    The condition says which taxonomy labels were in the prompt ('none' = no taxonomy), so runs
    with and without labels never share a folder.
    """
    folder = name or model_slug(model)
    return runs_dir / condition / folder, f"{condition}/{folder}"


# --------------------------------------------------------------------------- prompt


@dataclass(frozen=True)
class PromptTemplate:
    condition: str
    template: str
    guidelines: str
    files: dict[str, str]  # file name -> sha256 of its content

    @classmethod
    def load(cls, prompts_dir: Path, condition: str) -> "PromptTemplate":
        template_path = prompts_dir / f"extract_{condition}.txt"
        guidelines_path = prompts_dir / "guidelines_short.txt"
        template = template_path.read_text(encoding="utf-8")
        guidelines = guidelines_path.read_text(encoding="utf-8").strip()
        files = {p.name: _sha256(p.read_text(encoding="utf-8")) for p in (template_path, guidelines_path)}
        return cls(condition, template, guidelines, files)

    @property
    def hash(self) -> str:
        """Identifies the prompt version: changes whenever the template or the guidelines change."""
        return _sha256(self.template + "\x00" + self.guidelines)[:16]

    def render(self, unit: Unit, labels: str | None = None) -> str:
        values = {
            "GUIDELINES": self.guidelines,
            "AGENDA_ITEM": format_multi(unit.agenda_item),
            "PHASE": format_multi(unit.phase) or "(non indicata)",
            "TEXT": unit.text.strip(),
        }
        if labels is not None:
            values["LABELS"] = labels

        def sub(m: re.Match) -> str:
            name = m.group(1)
            if name not in values:
                raise KeyError(f"extract_{self.condition}.txt: no value for placeholder {{{{{name}}}}}")
            return values[name]

        return PLACEHOLDER.sub(sub, self.template)


def format_multi(value: str | None) -> str:
    """Fields holding several items separated by ' | ' become a bulleted list."""
    if not value:
        return ""
    parts = [p.strip() for p in value.split(" | ") if p.strip()]
    return parts[0] if len(parts) == 1 else "\n".join(f"- {p}" for p in parts)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- output parsing


def parse_topics(raw: str) -> list[str] | None:
    """Topics from a model response, or None if it does not follow the required JSON format.

    Tolerated: reasoning blocks (<think>...</think>), Markdown code fences, text around the JSON
    object, topics given as plain strings, '[nessun topic]' entries (dropped), duplicates (dropped).
    Not tolerated: no JSON object, no 'topics' list, more than two distinct topics.
    """
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL)  # opening tag in the chat template
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("topics"), list):
        return None
    topics: list[str] = []
    seen: set[str] = set()
    for item in data["topics"]:
        if isinstance(item, dict):
            item = item.get("topic")
        if not isinstance(item, str):
            return None
        topic = re.sub(r"\s+", " ", item).strip()
        if not topic or is_no_topic(topic):
            continue
        key = normalize_topic(topic)
        if key in seen:
            continue
        seen.add(key)
        topics.append(topic)
    if len(topics) > MAX_TOPICS:
        return None
    return topics


# --------------------------------------------------------------------------- one request


class ChatClient(Protocol):
    model: str

    def chat(self, messages: list[dict], params: GenerationParams, json_schema: dict | None = None) -> ChatResult: ...


def extract_one(client: ChatClient, prompt: str, params: GenerationParams) -> tuple[str, list[str], str]:
    """(status, topics, raw_output) for one unit and sample: one retry if the JSON is invalid."""
    messages = [{"role": "user", "content": prompt}]
    raws: list[str] = []
    try:
        for attempt in range(2):
            result = client.chat(messages, params, TOPICS_SCHEMA)
            raws.append(result.content)
            topics = parse_topics(result.content)
            if topics is not None:
                return "ok", topics, result.content
            logger.debug("invalid JSON (attempt %d, finish_reason=%s): %.200r",
                         attempt + 1, result.finish_reason, result.content)
            messages = messages + [
                {"role": "assistant", "content": result.content},
                {"role": "user", "content": RETRY_MESSAGE},
            ]
    except Exception as exc:  # noqa: BLE001 - every failure is recorded, never dropped
        logger.warning("request failed: %s: %s", type(exc).__name__, exc)
        return "error", [], "\n\n----- retry -----\n\n".join([*raws, f"{type(exc).__name__}: {exc}"])
    return "invalid_json", [], "\n\n----- retry -----\n\n".join(raws)


# --------------------------------------------------------------------------- run


@dataclass
class RunSummary:
    run_dir: Path
    todo: int
    skipped: int
    counts: dict[str, int]


def load_predictions(path: Path) -> dict[tuple[str, int], Prediction]:
    """Existing predictions of a run, last record per (unit, sample) winning."""
    if not path.exists():
        return {}
    return {(p.unit_id, p.sample_idx): p for p in read_jsonl(path, Prediction)}


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_meta(meta_path: Path, model: str, condition: str, cfg: ExtractionConfig) -> None:
    """Refuse to resume a run whose model, condition or generation parameters were different."""
    if not meta_path.exists():
        return
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    current = {"model": model, "condition": condition,
               **{k: v for k, v in asdict(cfg).items() if k in COMPARABLE_PARAMS}}
    previous = {"model": old.get("model"), "condition": old.get("condition"),
                **{k: v for k, v in (old.get("params") or {}).items() if k in COMPARABLE_PARAMS}}
    diffs = {k: (previous.get(k), v) for k, v in current.items() if previous.get(k) != v}
    if diffs:
        raise ValueError(
            f"{meta_path.parent} was run with different settings {diffs}: "
            "choose another --run-id or move the old run away"
        )


def run_extraction(
    units: list[Unit],
    client: ChatClient,
    template: PromptTemplate,
    cfg: ExtractionConfig,
    run_dir: Path,
    run_id: str,
    input_path: Path,
    base_url: str | None = None,
) -> RunSummary:
    pred_path = run_dir / "predictions.jsonl"
    meta_path = run_dir / "meta.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    check_meta(meta_path, client.model, template.condition, cfg)

    prompt_hash = template.hash
    existing = load_predictions(pred_path)
    if pred_path.exists():
        # Rewrite before appending: drops a line truncated by a hard kill, which would otherwise
        # be glued to the next appended record.
        write_jsonl(pred_path, existing.values())
    stale = {k for k, p in existing.items() if p.status == "ok" and p.prompt_hash != prompt_hash}
    if stale:
        logger.warning("%d predictions were made with a different prompt and will be redone", len(stale))
    done = {k for k, p in existing.items()
            if p.status == "ok" and p.prompt_hash == prompt_hash and p.model == client.model}

    samples = range(cfg.n_samples + 1)
    todo = [(s, u) for s in samples for u in units if (u.unit_id, s) not in done]
    skipped = len(units) * len(samples) - len(todo)
    retried = sum(1 for s, u in todo if (u.unit_id, s) in existing)
    logger.info("run %s: %d units x %d samples; %d already done, %d to do (%d retried after a failure)",
                run_id, len(units), len(samples), skipped, len(todo), retried)

    meta = {
        "run_id": run_id,
        "model": client.model,
        "condition": template.condition,
        "input": str(input_path),
        "n_units": len(units),
        "params": asdict(cfg),
        "prompt_hash": prompt_hash,
        "prompt_files": template.files,
        "base_url": base_url,
        "git_commit": git_commit(),
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(meta_path, meta)

    def job(sample_idx: int, unit: Unit) -> Prediction:
        status, topics, raw = extract_one(client, template.render(unit), cfg.generation(sample_idx))
        return Prediction(unit_id=unit.unit_id, run_id=run_id, model=client.model,
                          condition=template.condition, sample_idx=sample_idx, topics=topics,
                          status=status, raw_output=raw, prompt_hash=prompt_hash)

    counts: dict[str, int] = {}
    with pred_path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        futures = [pool.submit(job, s, u) for s, u in todo]
        try:
            for n, fut in enumerate(as_completed(futures), 1):
                pred = fut.result()
                out.write(pred.model_dump_json() + "\n")
                out.flush()
                existing[(pred.unit_id, pred.sample_idx)] = pred
                counts[pred.status] = counts.get(pred.status, 0) + 1
                if n % 10 == 0 or n == len(futures):
                    logger.info("%d/%d done %s", n, len(futures), counts)
        except KeyboardInterrupt:
            logger.warning("interrupted: finished requests are saved, rerun the same command to resume")
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    # Compact: one record per (unit, sample), in input order; units no longer in the input are kept.
    order = {u.unit_id: i for i, u in enumerate(units)}
    ordered = sorted(existing.values(), key=lambda p: (p.sample_idx, order.get(p.unit_id, len(order)), p.unit_id))
    write_jsonl(pred_path, ordered)

    totals: dict[str, int] = {}
    for p in ordered:
        totals[p.status] = totals.get(p.status, 0) + 1
    meta.update(finished=datetime.now().isoformat(timespec="seconds"), status_counts=totals)
    write_json(meta_path, meta)
    failed = [k for k, p in existing.items() if p.status != "ok"]
    if failed:
        logger.warning("%d predictions are not ok (invalid_json/error); rerun to retry them", len(failed))
    return RunSummary(run_dir, len(todo), skipped, totals)


def with_samples(cfg: ExtractionConfig, n_samples: int | None) -> ExtractionConfig:
    return cfg if n_samples is None else replace(cfg, n_samples=n_samples)
