import json
from datetime import date
from pathlib import Path

import pytest

from tind import extract as ex
from tind.io import read_jsonl
from tind.llm.client import ChatResult
from tind.schemas import Prediction, Unit


# --------------------------------------------------------------------------- parsing


@pytest.mark.parametrize("raw, expected", [
    ('{"topics": [{"topic": "Riforma del catasto"}]}', ["Riforma del catasto"]),
    ('{"topics": []}', []),
    ('```json\n{"topics": [{"topic": "A b c"}, {"topic": "D e f"}]}\n```', ["A b c", "D e f"]),
    ('<think>ragiono {</think>\n{"topics": [{"topic": "X y"}]}', ["X y"]),
    ('ragionamento</think>{"topics": ["X y"]}', ["X y"]),
    ('{"topics": [{"topic": "[nessun topic]"}]}', []),
    ('{"topics": [{"topic": "Quota 100"}, {"topic": " quota  100 "}]}', ["Quota 100"]),
    ('{"topics": [{"topic": "  a   b  "}]}', ["a b"]),
])
def test_parse_valid(raw, expected):
    assert ex.parse_topics(raw) == expected


@pytest.mark.parametrize("raw", [
    "", "nessun topic", '{"topics": [', '{"topic": "x"}', '{"topics": "x"}',
    '{"topics": [{"topic": 3}]}',
    '{"topics": [{"topic": "a"}, {"topic": "b"}, {"topic": "c"}]}',
])
def test_parse_invalid(raw):
    assert ex.parse_topics(raw) is None


# --------------------------------------------------------------------------- prompt


def make_unit(i: int, phase: str | None = "Dichiarazioni di voto") -> Unit:
    return Unit(unit_id=f"U{i}", legislature=16, year=2010, date=date(2010, 1, 1), sitting=1,
                agenda_item_id="tit00010", agenda_item="Primo titolo | Secondo titolo", phase=phase,
                speaker="X", speaker_id=1, group=None, government_role=None, n_turns=1, text=f"testo {i}")


def make_template(tmp_path: Path, body: str = "{{GUIDELINES}}\n{{AGENDA_ITEM}}\n{{PHASE}}\n{{TEXT}}") -> ex.PromptTemplate:
    (tmp_path / "extract_none.txt").write_text(body, encoding="utf-8")
    (tmp_path / "guidelines_short.txt").write_text("LINEE GUIDA\n", encoding="utf-8")
    return ex.PromptTemplate.load(tmp_path, "none")


def test_render(tmp_path):
    t = make_template(tmp_path)
    assert t.render(make_unit(1)) == "LINEE GUIDA\n- Primo titolo\n- Secondo titolo\nDichiarazioni di voto\ntesto 1"
    assert "(non indicata)" in t.render(make_unit(1, phase=None))


def test_render_unknown_placeholder(tmp_path):
    with pytest.raises(KeyError):
        make_template(tmp_path, "{{TEXT}} {{LABELS}}").render(make_unit(1))


def test_json_braces_in_template_are_kept(tmp_path):
    t = make_template(tmp_path, '{{TEXT}} {"topics": []}')
    assert t.render(make_unit(1)) == 'testo 1 {"topics": []}'


def test_run_location():
    root = Path("outputs/runs")
    assert ex.run_location(root, "Qwen/Qwen2.5-72B-Instruct", "none") == (
        root / "none" / "Qwen_Qwen2.5-72B-Instruct", "none/Qwen_Qwen2.5-72B-Instruct")
    assert ex.run_location(root, "qwen4:35b-a3b", "cap")[0] == root / "cap" / "qwen4_35b-a3b"
    assert ex.run_location(root, "m", "none", "prova")[1] == "none/prova"


# --------------------------------------------------------------------------- run and resume


class FakeClient:
    """Answers by unit text; units listed in `bad` give invalid JSON, in `boom` raise an error."""

    model = "fake-model"

    def __init__(self, bad=(), boom=()):
        self.bad, self.boom, self.calls = set(bad), set(boom), []

    def chat(self, messages, params, json_schema=None):
        prompt = messages[0]["content"]
        uid = prompt.rsplit("testo ", 1)[1].strip()
        self.calls.append((uid, params.temperature, len(messages)))
        if uid in self.boom:
            raise ConnectionError("down")
        if uid in self.bad:
            return ChatResult("non JSON", "stop", cached=False)
        return ChatResult(json.dumps({"topics": [{"topic": f"Topic {uid}"}]}), "stop", cached=False)


def make_cfg(n_samples=1) -> ex.ExtractionConfig:
    return ex.ExtractionConfig(seed=1, temperature=0.0, n_samples=n_samples, sample_temperature=0.7, top_p=1.0,
                               max_tokens=100, response_format="json_schema", concurrency=2, timeout=10,
                               max_api_retries=0)


def run(tmp_path, client, units, cfg=None, template=None):
    template = template or make_template(tmp_path)
    return ex.run_extraction(units, client, template, cfg or make_cfg(), tmp_path / "run", "r", Path("in.xlsx"))


def preds(tmp_path) -> list[Prediction]:
    return list(read_jsonl(tmp_path / "run" / "predictions.jsonl", Prediction))


def test_run_statuses_and_samples(tmp_path):
    units = [make_unit(i) for i in range(3)]
    client = FakeClient(bad={"1"}, boom={"2"})
    summary = run(tmp_path, client, units)
    out = preds(tmp_path)
    assert len(out) == 6  # 3 units x (1 + 1 sample), one record each
    assert [(p.unit_id, p.sample_idx) for p in out][:3] == [("U0", 0), ("U1", 0), ("U2", 0)]
    by = {(p.unit_id, p.sample_idx): p for p in out}
    assert by[("U0", 0)].topics == ["Topic 0"] and by[("U0", 0)].status == "ok"
    assert by[("U1", 0)].status == "invalid_json" and by[("U1", 0)].topics == []
    assert by[("U2", 0)].status == "error" and "ConnectionError" in by[("U2", 0)].raw_output
    assert summary.counts == {"ok": 2, "invalid_json": 2, "error": 2}
    # invalid JSON gets exactly one retry, with the bad answer and a correction in the conversation
    assert sorted(n for uid, _, n in client.calls if uid == "1") == [1, 1, 3, 3]
    # sample 0 at temperature 0, sample 1 at sample_temperature
    assert {t for uid, t, _ in client.calls if uid == "0"} == {0.0, 0.7}
    meta = json.loads((tmp_path / "run" / "meta.json").read_text())
    assert meta["status_counts"] == summary.counts and meta["prompt_hash"]


def test_resume_skips_ok_and_retries_failures(tmp_path):
    units = [make_unit(i) for i in range(3)]
    run(tmp_path, FakeClient(bad={"1"}, boom={"2"}), units)
    client = FakeClient()
    summary = run(tmp_path, client, units)
    assert summary.skipped == 2 and summary.todo == 4
    assert {uid for uid, _, _ in client.calls} == {"1", "2"}
    assert all(p.status == "ok" for p in preds(tmp_path)) and len(preds(tmp_path)) == 6


def test_resume_after_interruption_with_truncated_line(tmp_path):
    units = [make_unit(i) for i in range(2)]
    run(tmp_path, FakeClient(), units, cfg=make_cfg(0))
    path = tmp_path / "run" / "predictions.jsonl"
    lines = path.read_text().splitlines()
    path.write_text(lines[0] + "\n" + lines[1][:20])  # second write cut in the middle
    client = FakeClient()
    run(tmp_path, client, units, cfg=make_cfg(0))
    assert [uid for uid, _, _ in client.calls] == ["1"]
    assert len(preds(tmp_path)) == 2


def test_two_interruptions_in_a_row(tmp_path, monkeypatch):
    units = [make_unit(i) for i in range(3)]
    run(tmp_path, FakeClient(), units[:1], cfg=make_cfg(0))
    path = tmp_path / "run" / "predictions.jsonl"
    path.write_text(path.read_text() + '{"unit_id": "U1", "ru')  # killed while writing
    # second run killed before compaction: only the appends happen
    real_sorted = sorted
    def boom(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(ex, "sorted", boom, raising=False)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, FakeClient(), units[:2], cfg=make_cfg(0))
    monkeypatch.setattr(ex, "sorted", real_sorted, raising=False)
    client = FakeClient()
    run(tmp_path, client, units, cfg=make_cfg(0))
    assert [uid for uid, _, _ in client.calls] == ["2"]
    assert [p.unit_id for p in preds(tmp_path)] == ["U0", "U1", "U2"]


def test_more_samples_later_only_adds(tmp_path):
    units = [make_unit(i) for i in range(2)]
    run(tmp_path, FakeClient(), units, cfg=make_cfg(0))
    client = FakeClient()
    run(tmp_path, client, units, cfg=make_cfg(2))
    assert sorted(client.calls) == [("0", 0.7, 1)] * 2 + [("1", 0.7, 1)] * 2


def test_changed_prompt_is_redone(tmp_path):
    units = [make_unit(0)]
    run(tmp_path, FakeClient(), units, cfg=make_cfg(0))
    client = FakeClient()
    run(tmp_path, client, units, cfg=make_cfg(0),
        template=make_template(tmp_path, "{{GUIDELINES}} nuova versione {{TEXT}}"))
    assert len(client.calls) == 1


def test_changed_params_refused(tmp_path):
    units = [make_unit(0)]
    run(tmp_path, FakeClient(), units)
    cfg = make_cfg()
    cfg.sample_temperature = 1.0
    with pytest.raises(ValueError, match="different settings"):
        run(tmp_path, FakeClient(), units, cfg=cfg)


def test_config_override():
    data = {"extraction": {**vars(make_cfg())}, "models": {"m": {"max_tokens": 9}}}
    assert ex.ExtractionConfig.from_yaml(data, "m").max_tokens == 9
    assert ex.ExtractionConfig.from_yaml(data, "other").max_tokens == 100
    data["models"]["m"]["tempreature"] = 1
    with pytest.raises(ValueError):
        ex.ExtractionConfig.from_yaml(data, "m")


# --------------------------------------------------------------------------- truncation guard


class _Usage:
    def __init__(self, n):
        self.n = n

    def model_dump(self):
        return {"prompt_tokens": self.n, "completion_tokens": 5}


class _Resp:
    def __init__(self, n):
        msg = type("M", (), {"content": '{"topics": []}'})()
        self.choices = [type("C", (), {"message": msg, "finish_reason": "stop"})()]
        self.usage = _Usage(n)


def test_truncated_prompt_is_not_cached(tmp_path):
    from tind.llm.cache import ResponseCache
    from tind.llm.client import LLMClient, TruncatedPromptError

    client = LLMClient("http://x/v1", "k", "m", ResponseCache(tmp_path / "cache"))
    params = make_cfg().generation(0)
    messages = [{"role": "user", "content": "parola " * 1000}]  # 7000 characters
    client._client = type("O", (), {})()
    client._client.chat = type("Ch", (), {})()
    client._client.chat.completions = type("Co", (), {"create": staticmethod(lambda **k: _Resp(500))})()
    with pytest.raises(TruncatedPromptError):
        client.chat(messages, params)
    assert not list((tmp_path / "cache").rglob("*.json"))
    client._client.chat.completions.create = staticmethod(lambda **k: _Resp(1500))
    assert client.chat(messages, params).content == '{"topics": []}'
    assert client.chat(messages, params).cached
