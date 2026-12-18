from datetime import date
from pathlib import Path

from tind.io import read_jsonl
from tind.schemas import TaxonomyLabels, Unit
from tind.taxonomies import eurovoc as ev


def raw(label, score, mt=True):
    return {"label": label, "score": score, "description": f"desc {label}",
            "mt": {"label": "m" + label, "description": "mt"} if mt else {},
            "do": {"label": "d", "description": "DOM"} if mt else {}}


def unit(i, agenda="Primo | Secondo"):
    return Unit(unit_id=f"U{i}", legislature=16, year=2010, date=date(2010, 1, 1), sitting=1,
                agenda_item_id="t", agenda_item=agenda, phase=None, speaker="X", speaker_id=1,
                group=None, government_role=None, n_turns=1, text=f"testo {i}")


CFG = ev.EuroVocConfig(model="it", threshold=0.5, top_k=2, title_field="agenda_item",
                       concurrency=2, timeout=5, max_retries=0)


def test_to_labels_sorted_and_select():
    rec = ev.to_labels("U1", "it", [raw("1", 0.2), raw("2", 0.9), raw("3", 0.6, mt=False), raw("4", 0.55)])
    assert rec.labels == [("2", 0.9), ("3", 0.6), ("4", 0.55), ("1", 0.2)]
    assert rec.details[0].mt_label == "m2" and rec.details[1].mt_label is None
    assert [d.label for d in ev.select_labels(rec, 0.5, 2)] == ["2", "3"]
    assert ev.select_labels(rec, 0.95, 5) == []


def test_title():
    assert ev.title_of(unit(1), "agenda_item") == "Primo. Secondo"


class FakeKevlar:
    url = "http://fake/predict"

    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), []

    def predict(self, title, text, model, threshold):
        self.calls.append(text)
        if text in self.fail:
            raise ev.KevlarError("HTTP 500: boom")
        return [raw("7", 0.8), raw("8", 0.1)]


def test_run_and_resume(tmp_path):
    units = [unit(i) for i in range(3)]
    counts = ev.run_eurovoc(units, FakeKevlar(fail={"testo 1"}), CFG, tmp_path, Path("in.xlsx"))
    assert counts == {"ok": 2, "error": 1}
    recs = list(read_jsonl(tmp_path / "eurovoc.jsonl", TaxonomyLabels))
    assert [r.unit_id for r in recs] == ["U0", "U1", "U2"]
    assert recs[1].status == "error" and "boom" in recs[1].error
    client = FakeKevlar()
    assert ev.run_eurovoc(units, client, CFG, tmp_path, Path("in.xlsx")) == {"ok": 3}
    assert client.calls == ["testo 1"]
    assert len(list(read_jsonl(tmp_path / "eurovoc.jsonl", TaxonomyLabels))) == 3


def test_cap_labels_and_selection():
    from tind.taxonomies import cap
    rec = cap.probs_to_labels("U1", "m", [0.1, 0.7, 0.2], {0: "Other", 1: "Health", 2: "Labor"})
    assert rec.labels == [("Health", 0.7), ("Labor", 0.2), ("Other", 0.1)]
    assert [d.label for d in cap.select_labels(rec, 2)] == ["Health", "Labor"]
    assert cap.select_labels(rec, 3, min_confidence=0.8) == []
