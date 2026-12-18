from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

from tind import pairs as P

CFG = P.PairsConfig(seed=1, annotator_aliases={"hida": "ida"}, equivalence_annotators=["sara", "alessio"],
                    artificial_ratio=0.5, hard_share=0.7, similar_threshold=0.5)
HEADER = ["unit_id", "legislature", "year", "date", "sitting", "agenda_item_id", "agenda_item", "phase",
          "speaker", "speaker_id", "group", "government_role", "n_turns", "n_chars", "text",
          "topic", "stance", "topic-2", "stance-2", "more-topics"]


def write_topics(path: Path, topics: dict[str, tuple[str, str]]) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.append(HEADER)
    for i, (uid, (t1, t2)) in enumerate(topics.items()):
        ws.append([uid, 16.0, 2008.0, "2008-12-11 00:00:00", 100.0 + i, "tit00040", f"Punto {i}", "Discussione",
                   f"Oratore {i}", 300000.0 + i, "PdL", None, 1.0, 100.0, f"Testo dell'unità {uid}",
                   t1 or None, None, t2 or None, None, "False"])
    wb.save(path)
    return path


BASE_IDA = {
    "u1": ("Riforma delle pensioni", ""),
    "u2": ("Fondi per l'alluvione in Piemonte", "Abolizione dell'ICI sulla prima casa"),
    "u3": ("Istituzione delle ronde", ""),
    "u4": (P.NO_TOPIC, ""),
    "u5": ("", ""),
}
BASE_CAM = {
    "u1": ("Riforma del sistema pensionistico", "Età pensionabile delle donne"),
    "u2": ("Fondi alluvione Piemonte", "Abolizione ICI"),
    "u3": ("Ronde contro la violenza", ""),
    "u4": ("Tagli alla scuola", ""),
    "u5": ("Riforma della scuola", ""),
}


@pytest.fixture
def env(tmp_path):
    def run(ida=BASE_IDA, cam=BASE_CAM, order=("ida", "cam")):
        files = {"ida": write_topics(tmp_path / "v2-hida.xlsx", ida),
                 "cam": write_topics(tmp_path / "v2-camilla.xlsx", cam)}
        inputs = [(P.annotator_from_path(files[k], CFG.annotator_aliases), files[k]) for k in order]
        outputs = {n: tmp_path / f"pairs_{n}.xlsx" for n in CFG.equivalence_annotators}
        report = P.sync(inputs, outputs, CFG, today="2026-12-17", registry=tmp_path / "pairs.jsonl")
        return report, outputs
    return run


def rows(path: Path) -> list[dict[str, str]]:
    return P.read_annotation_sheet(path, "x").rows


def annotate(path: Path, code: str, label: str, note: str = "") -> None:
    wb = load_workbook(path)
    ws = wb[P.MAIN_SHEET]
    header = [c.value for c in ws[1]]
    for r in ws.iter_rows(min_row=2):
        if r[header.index("Codice")].value == code:
            r[header.index("Annotazione")].value = label
            r[header.index("Note")].value = note or None
    wb.save(path)


def test_annotator_name_and_aliases():
    assert P.annotator_from_path(Path("v2-hida.xlsx"), {"hida": "ida"}) == "ida"
    assert P.annotator_from_path(Path("v10_camilla.xlsx"), {}) == "camilla"


def test_pair_id_is_symmetric_and_normalized():
    a = P.Endpoint("ida", "u1", 1, "Abolizione ICI")
    b = P.Endpoint("camilla", "u1", 1, "Fondi alluvione")
    assert P.make_pair_id(a, b) == P.make_pair_id(b, a)
    a2 = P.Endpoint("ida", "u1", 2, "  abolizione  ICI. ")
    assert P.make_pair_id(a2, b) == P.make_pair_id(a, b)
    assert P.orient(a, b, P.make_pair_id(a, b)) == P.orient(b, a, P.make_pair_id(a, b))


def test_cartesian_product_sizes(env):
    report, outputs = env()
    # u1: 1x2, u2: 2x2, u3: 1x1; u4 no_topic and u5 missing give nothing
    assert report.aligned_total == 7
    aligned = [r for r in rows(outputs["sara"]) if r["source"] == "aligned"]
    assert len(aligned) == 7
    for r in rows(outputs["sara"]):
        assert {r["A: annotator"], r["B: annotator"]} == {"ida", "camilla"}
        if r["source"] != "aligned":
            assert r["A: unit_id"] != r["B: unit_id"]


def test_artificial_share_is_capped(env):
    report, outputs = env()
    artificial = sum(v for k, v in report.new_pairs.items() if k != "aligned")
    assert artificial == round(7 * CFG.artificial_ratio)


def test_same_pairs_and_orientation_different_row_order(env):
    _, outputs = env()
    sara, alessio = rows(outputs["sara"]), rows(outputs["alessio"])
    key = lambda r: (r["pair_id"], r["Codice"], r["Topic A"], r["Topic B"])
    assert sorted(map(key, sara)) == sorted(map(key, alessio))
    assert [r["pair_id"] for r in sara] != [r["pair_id"] for r in alessio]


def test_input_order_does_not_matter(env, tmp_path):
    _, outputs = env(order=("ida", "cam"))
    first = {(r["pair_id"], r["Topic A"]) for r in rows(outputs["sara"])}
    for p in outputs.values():
        p.unlink()
    _, outputs = env(order=("cam", "ida"))
    assert {(r["pair_id"], r["Topic A"]) for r in rows(outputs["sara"])} == first


def test_rerun_is_idempotent(env):
    _, outputs = env()
    before = rows(outputs["sara"])
    report, _ = env()
    assert rows(outputs["sara"]) == before
    assert report.per_sheet["sara"]["added"] == 0


def test_incremental_update_keeps_annotations(env):
    _, outputs = env()
    sara = rows(outputs["sara"])
    by_topic = {(r["Topic A"], r["Topic B"]): r for r in sara}
    # Annotate the pair with "Istituzione delle ronde" (to be changed) and one stable pair.
    ronde = next(r for r in sara if "Istituzione delle ronde" in (r["Topic A"], r["Topic B"]) and r["source"] == "aligned")
    stable = next(r for r in sara if "Abolizione ICI" in (r["Topic A"], r["Topic B"])
                  and "Abolizione dell'ICI sulla prima casa" in (r["Topic A"], r["Topic B"]))
    annotate(outputs["sara"], ronde["Codice"], "EQ")
    annotate(outputs["sara"], stable["Codice"], "EQ", "ok")
    # Unannotated pair to be removed: Camilla deletes "Età pensionabile delle donne".
    eta = [r["Codice"] for r in sara if "Età pensionabile delle donne" in (r["Topic A"], r["Topic B"])]

    ida = dict(BASE_IDA, u3=("Istituzione delle ronde cittadine", ""), u5=("Riforma scolastica", ""))
    cam = dict(BASE_CAM, u1=("Riforma del sistema pensionistico", ""))
    report, _ = env(ida=ida, cam=cam)
    new_rows = rows(outputs["sara"])
    by_code = {r["Codice"]: r for r in new_rows}

    # Old rows keep their position and annotations.
    old_codes = [r["Codice"] for r in sara if r["Codice"] in by_code]
    assert [r["Codice"] for r in new_rows[:len(old_codes)]] == old_codes
    assert by_code[stable["Codice"]]["Annotazione"] == "EQ"
    assert by_code[stable["Codice"]]["Note"] == "ok"
    assert by_code[stable["Codice"]]["Stato"] == ""
    # Changed topic: the annotated pair becomes obsolete, the new one points to it.
    assert by_code[ronde["Codice"]]["Stato"] == P.OBSOLETE
    hinted = [r for r in new_rows if r["Stato"] == P.SIMILAR_PREFIX + ronde["Codice"]]
    assert len(hinted) == 1
    # Removed unannotated aligned pairs are gone.
    assert all(c not in by_code for c in eta)
    # New unit u5 is appended at the end with a new batch.
    assert any(r["batch"] == "2" and r["source"] == "aligned" and r["A: unit_id"] == "u5" for r in new_rows)
    assert all(r["batch"] == "2" for r in new_rows[len(old_codes):])
    assert report.per_sheet["sara"]["obsolete"] >= 1
    # Alessio had annotated nothing: the obsolete pair is simply dropped there.
    assert ronde["Codice"] not in {r["Codice"] for r in rows(outputs["alessio"])}


def test_recreated_workbook_gets_same_codes(env):
    _, outputs = env()
    sara = {(r["pair_id"], r["Codice"]) for r in rows(outputs["sara"])}
    outputs["alessio"].unlink()
    env()
    assert {(r["pair_id"], r["Codice"]) for r in rows(outputs["alessio"])} == sara


def test_restored_topic_clears_obsolete(env):
    _, outputs = env()
    r0 = next(r for r in rows(outputs["sara"]) if r["source"] == "aligned" and r["A: unit_id"] == "u3")
    annotate(outputs["sara"], r0["Codice"], "UNRELATED")
    env(ida=dict(BASE_IDA, u3=("", "")))
    assert next(r for r in rows(outputs["sara"]) if r["Codice"] == r0["Codice"])["Stato"] == P.OBSOLETE
    env()
    assert next(r for r in rows(outputs["sara"]) if r["Codice"] == r0["Codice"])["Stato"] == ""


def test_no_topic_variants():
    for t in ["[nessun topic]", "[Nessun Topic]", " [nessun  topic] ", "nessun topic"]:
        assert P.is_no_topic(t)
    assert not P.is_no_topic("Nessun taglio alla sanità")


def test_no_topic_on_either_side_gives_no_pairs(env):
    report, outputs = env()
    units = {r[f"{s}: unit_id"] for r in rows(outputs["sara"]) for s in "AB"}
    # u4: ida [nessun topic] vs camilla topic; u5: ida not annotated
    assert "u4" not in units and "u5" not in units
