"""main.py(デモ)と docker-compose.yml のテスト。Docker は使わない(コンテナは起動しない)。"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

import main as demo

COMPOSE = yaml.safe_load(
    (Path(__file__).parent.parent / "docker-compose.yml").read_text(encoding="utf-8")
)
RAG_CLASSES = [
    "NaiveRAG", "MultimodalRAG", "HyDERAG", "CorrectiveRAG",
    "GraphRAG", "HybridRAG", "AdaptiveRAG", "AgenticRAG",
]


def test_main_continues_when_one_rag_fails_to_initialize(monkeypatch, capsys):
    class Ok:
        def run(self, question):
            return "OK"

    class Broken:
        def __init__(self):
            raise RuntimeError("初期化に失敗")

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    for name in RAG_CLASSES:
        monkeypatch.setattr(demo, name, Broken if name == "HyDERAG" else Ok)

    demo.main()
    out = capsys.readouterr().out
    assert out.count("回答: OK") == 7
    assert "初期化に失敗" in out


def test_ollama_is_only_published_on_localhost():
    ports = COMPOSE["services"]["ollama"]["ports"]
    assert ports and all(str(p).startswith("127.0.0.1:") for p in ports)


def test_ollama_images_are_pinned_to_the_same_version():
    images = {COMPOSE["services"][s]["image"] for s in ("ollama", "ollama-pull")}
    assert len(images) == 1
    name, _, tag = images.pop().partition(":")
    assert name == "ollama/ollama" and tag and tag != "latest"


@pytest.mark.skipif(shutil.which("sh") is None, reason="sh が無い環境では実行できない")
@pytest.mark.parametrize("failing", ["llama3.1", "nomic-embed-text", None])
def test_pull_script_fails_if_any_model_fails(tmp_path, failing):
    # 偽の ollama コマンドを関数で先に定義し、compose の command をそのまま実行する
    script = COMPOSE["services"]["ollama-pull"]["command"][0]
    fake = f'ollama() {{ [ "$1" = list ] && return 0; [ "$2" != "{failing}" ]; }}\n'
    result = subprocess.run(
        [shutil.which("sh"), "-c", fake + script], cwd=tmp_path, env=dict(os.environ)
    )
    assert (result.returncode != 0) == (failing is not None)
