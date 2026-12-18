"""Single entry point for the pipeline stages."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
import yaml

from tind import pairs as pairs_mod

app = typer.Typer(no_args_is_help=True, add_completion=False)
logger = logging.getLogger("tind")


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "openai"):
        logging.getLogger(noisy).setLevel(logging.DEBUG if verbose else logging.WARNING)


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@app.command("pairs")
def pairs_command(
    inputs: Annotated[list[str], typer.Argument(
        help="Topic annotation workbooks, e.g. v2-hida.xlsx v2-camilla.xlsx. "
             "The annotator is read from the file name; use name=path to override.")],
    config: Annotated[Path, typer.Option(help="Stage-4 parameters.")] = Path("configs/pairs.yaml"),
    paths: Annotated[Path, typer.Option(help="Path configuration.")] = Path("configs/paths.yaml"),
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Report what would change, write nothing.")] = False,
) -> None:
    """Stage 4: build or update the equivalence annotation workbooks (one per annotator)."""
    cfg = pairs_mod.PairsConfig(**_load_yaml(config))
    p = _load_yaml(paths)["pairs"]

    parsed: list[tuple[str, Path]] = []
    for item in inputs:
        if "=" in item and not Path(item).exists():
            name, _, path = item.partition("=")
            parsed.append((name.strip(), Path(path)))
        else:
            parsed.append((pairs_mod.annotator_from_path(Path(item), cfg.annotator_aliases), Path(item)))
    if len(parsed) != 2:
        raise typer.BadParameter("exactly two topic annotation workbooks are expected")
    for name, path in parsed:
        if not path.exists():
            raise typer.BadParameter(f"{path} does not exist")
        logger.info("topic annotator %s <- %s", name, path)

    annotation_dir = Path(p["annotation_dir"])
    outputs = {name: annotation_dir / f"pairs_{name}.xlsx" for name in cfg.equivalence_annotators}

    if dry_run:
        pairs_mod.sync(parsed, outputs, cfg, write=False)
        logger.info("dry run: nothing written")
        return
    backup_path = pairs_mod.backup([path for _, path in parsed] + list(outputs.values()), Path(p["backup_dir"]))
    logger.info("backup in %s", backup_path)
    report = pairs_mod.sync(parsed, outputs, cfg, registry=Path(p["registry"]))
    pairs_mod.append_log(Path(p["sync_log"]), report, cfg, parsed, backup_path)
    for name, path in outputs.items():
        logger.info("written %s", path)


@app.command("labels")
def labels_command(
    taxonomy: Annotated[str, typer.Argument(help="Taxonomy: eurovoc or cap.")],
    input: Annotated[Path, typer.Argument(
        help="Topic annotation workbook (e.g. v3-hida.xlsx). Only unit metadata and text are read.")],
    limit: Annotated[int | None, typer.Option(help="Only the first N units (for testing).")] = None,
    config: Annotated[Path, typer.Option(help="Taxonomy parameters.")] = Path("configs/taxonomies.yaml"),
    paths: Annotated[Path, typer.Option(help="Path configuration.")] = Path("configs/paths.yaml"),
) -> None:
    """Stage 2: automatic taxonomy labels for each unit (resumable)."""
    import os

    from dotenv import load_dotenv

    from tind.io import read_units_from_workbook
    from tind.taxonomies import cap, eurovoc

    if taxonomy not in ("eurovoc", "cap"):
        raise typer.BadParameter("taxonomy must be 'eurovoc' or 'cap'")
    if not input.exists():
        raise typer.BadParameter(f"{input} does not exist")
    p = _load_yaml(paths)["labels"]
    load_dotenv(p["env_file"])
    units = read_units_from_workbook(input)
    if limit is not None:
        units = units[:limit]

    if taxonomy == "cap":
        cap_cfg = cap.CAPConfig(**_load_yaml(config)["cap"])
        clf = cap.CAPClassifier(cap_cfg, Path(p["hf_cache_dir"]), os.environ.get("HF_TOKEN") or None)
        counts = cap.run_cap(units, clf, cap_cfg, Path(p["labels_dir"]), input)
        logger.info("written %s: %s", Path(p["labels_dir"]) / "cap.jsonl", counts)
        return

    cfg = eurovoc.EuroVocConfig(**_load_yaml(config)["eurovoc"])
    url = os.environ.get("KEVLAR_API_URL")
    if not url:
        raise typer.BadParameter(f"KEVLAR_API_URL must be set in {p['env_file']}")
    client = eurovoc.KevlarClient(url, os.environ.get("KEVLAR_TOKEN"), cfg.timeout, cfg.max_retries)
    counts = eurovoc.run_eurovoc(units, client, cfg, Path(p["labels_dir"]), input)
    logger.info("written %s: %s", Path(p["labels_dir"]) / "eurovoc.jsonl", counts)


@app.command("extract")
def extract_command(
    input: Annotated[Path, typer.Argument(
        help="Topic annotation workbook (e.g. v3-hida.xlsx). Only unit metadata and text are read; "
             "the annotations are ignored.")],
    model: Annotated[str, typer.Argument(help="Model name as served by the endpoint.")],
    condition: Annotated[str, typer.Option(
        help="Taxonomy labels in the prompt: none (no taxonomy), cap, eurovoc, both. "
             "Each condition has its own folder: outputs/runs/<condition>/<model>/.")] = "none",
    n_samples: Annotated[int | None, typer.Option(
        help="Extra samples at temperature > 0 (default from configs/models.yaml).")] = None,
    run_id: Annotated[str | None, typer.Option(
        help="Folder name inside outputs/runs/<condition>/ (default: the model name).")] = None,
    limit: Annotated[int | None, typer.Option(help="Only the first N units (for testing).")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Log the prompt of the first unit, call nothing.")] = False,
    config: Annotated[Path, typer.Option(help="Model parameters.")] = Path("configs/models.yaml"),
    paths: Annotated[Path, typer.Option(help="Path configuration.")] = Path("configs/paths.yaml"),
) -> None:
    """Stage 3: extract 0-2 policy topics per unit with an LLM (resumable)."""
    import os

    from dotenv import load_dotenv

    from tind import extract as ex
    from tind.io import read_units_from_workbook
    from tind.llm.cache import ResponseCache
    from tind.llm.client import LLMClient

    if condition not in ex.CONDITIONS:
        raise typer.BadParameter(f"condition must be one of {ex.CONDITIONS}")
    if condition != "none":
        raise typer.BadParameter("only 'none' is available until the stage-2 taxonomy labels exist")
    if not input.exists():
        raise typer.BadParameter(f"{input} does not exist")

    p = _load_yaml(paths)["extract"]
    cfg = ex.with_samples(ex.ExtractionConfig.from_yaml(_load_yaml(config), model), n_samples)
    template = ex.PromptTemplate.load(Path(p["prompts_dir"]), condition)
    units = read_units_from_workbook(input)
    if limit is not None:
        units = units[:limit]
    logger.info("%d units from %s; prompt %s (hash %s)", len(units), input, template.files, template.hash)

    if dry_run:
        logger.info("prompt for %s:\n%s", units[0].unit_id, template.render(units[0]))
        return

    load_dotenv(p["env_file"])
    base_url, api_key = os.environ.get("OPENAI_BASE_URL"), os.environ.get("OPENAI_API_KEY")
    if not base_url or not api_key:
        raise typer.BadParameter(f"OPENAI_BASE_URL and OPENAI_API_KEY must be set in {p['env_file']}")
    client = LLMClient(base_url, api_key, model, ResponseCache(Path(p["cache_dir"])),
                       timeout=cfg.timeout, max_retries=cfg.max_api_retries)
    run_dir, rid = ex.run_location(Path(p["runs_dir"]), model, condition, run_id)
    summary = ex.run_extraction(units, client, template, cfg, run_dir, rid, input, base_url)
    logger.info("written %s: %s", summary.run_dir / "predictions.jsonl", summary.counts)


if __name__ == "__main__":
    app()
