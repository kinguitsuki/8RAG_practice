"""実装まとめ(docs/implementation_summary.md)の図・表が、コードとずれていないかを確かめるテスト。

コードを変えて挙動が変わると、記録した値と食い違ってここで落ちる。そのときは
    python scripts/measure_rags.py && python scripts/plot_implementation.py
を実行し、doc の表も直す。"""
import json
from pathlib import Path

import pytest

from scripts import measure_rags
from scripts.flow_spec import BRANCHES, FLOWS

ROOT = Path(__file__).parent.parent
RECORDED = json.loads(measure_rags.OUT.read_text(encoding="utf-8"))
DOCS = ("docs/implementation_summary.md", "docs/en/implementation_summary.md")


@pytest.mark.parametrize(
    "key, measure",
    [
        ("scenarios", measure_rags.measure_scenarios),
        ("sample_data", measure_rags.measure_sample_data),
        ("top_k", measure_rags.measure_top_k),
        ("min_score", measure_rags.measure_min_score),
        ("chunking", measure_rags.measure_chunking),
        ("hyde", measure_rags.measure_hyde),
        ("metric", measure_rags.measure_metric),
    ],
)
def test_recorded_values_match_the_code(key, measure):
    # recursion_limit は LangGraph の数え方しだいで変わりうるので、ここでは比べない
    # (上限で止まること自体は test_rag_architectures.py で確かめている)
    assert json.loads(json.dumps(measure())) == RECORDED[key]


@pytest.mark.parametrize("flow", FLOWS + BRANCHES, ids=lambda f: str(f["title"]))
def test_names_in_the_figures_exist_in_the_code(flow):
    source = (ROOT / "rag" / f"{flow['module']}.py").read_text(encoding="utf-8").replace("self.", "")
    for *_, code in flow["nodes"]:
        for name in code.split(", "):
            assert name in source, f"{flow['module']}.py に {name!r} が無い"


@pytest.mark.parametrize("doc", DOCS)
def test_call_table_in_the_docs_matches_the_records(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    for name, s in RECORDED["scenarios"].items():
        row = f"| `{name}` | {s['llm_calls']} | {s['searches']} | {s['steps']} |"
        assert row in text, f"{doc} の表に {row} が無い"


@pytest.mark.parametrize("name", ["README.md", "README.en.md"])
def test_hyde_values_match_the_readme(name):
    readme = (ROOT / name).read_text(encoding="utf-8")
    for row in RECORDED["hyde"]:
        if row["key"] in ("question", "vague", "specific"):  # README の表にある 3 行
            assert f"| {row['gold']:.3f} | {row['best_other']:.3f} |" in readme


@pytest.mark.parametrize("doc", DOCS)
def test_hyde_and_min_score_tables_in_the_docs_match_the_records(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    for row in RECORDED["hyde"]:
        assert f"| {row['gold']:.3f} | {row['best_other']:.3f} |" in text
    for row in RECORDED["min_score"]["sweep"]:
        same, para = row["same_words"], row["paraphrased"]
        cells = f"| {same['kept']} | {same['unrelated']:.2f} | {para['kept']} | {para['unrelated']:.2f} | {para['empty']} |"
        assert cells in text, f"{doc} の表に {cells} が無い"
