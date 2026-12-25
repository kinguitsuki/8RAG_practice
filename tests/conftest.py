"""テスト用の部品。API キー・Ollama・faiss が無くても、各 RAG の検索の流れを確かめられる。

考え方: LLM は「受け取ったプロンプトをそのまま返す偽物」に差し替える。
そうすると、回答の文字列を見れば「どの文書が根拠として LLM に渡ったか」が分かる。
= RAG の肝である検索(どの文書を拾うか)を、LLM の気まぐれなしで検査できる。
"""
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).parent.parent))


class BigramEmbeddings(Embeddings):
    """文字 2 文字組(bigram)の出現数をベクトルにする、決定的な埋め込み。
    意味ではなく文字面の近さで検索されるが、テストには十分で、毎回同じ結果になる。"""

    DIM = 512

    def _vec(self, text: str) -> List[float]:
        v = [0.0] * self.DIM
        for i in range(len(text) - 1):
            v[hash(text[i : i + 2]) % self.DIM] += 1.0
        return v

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


class EchoChat(BaseChatModel):
    """responder(prompt文字列) の戻り値を回答として返す偽の LLM。
    既定では prompt をそのまま返す。"""

    responder: Optional[Callable[[str], str]] = None
    structured: Optional[Callable[[str], Any]] = None

    @property
    def _llm_type(self) -> str:
        return "echo"

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = "\n".join(str(m.content) for m in messages)
        text = self.responder(prompt) if self.responder else prompt
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda x: self.structured(str(x)))


@pytest.fixture
def make_rag(monkeypatch):
    """make_rag(クラス, responder=None, structured=None) で、偽 LLM・偽埋め込みの RAG を作る。"""

    def _make(cls, responder=None, structured=None):
        llm = EchoChat(responder=responder, structured=structured)
        emb = BigramEmbeddings()
        # from rag.common import get_llm のように名前ごと取り込まれているので、
        # 読み込み済みの rag.* モジュールすべてで差し替える(HybridRAG が GraphRAG を内部で使うため)
        for name, mod in list(sys.modules.items()):
            if name.startswith("rag.") and mod is not None:
                if hasattr(mod, "get_llm"):
                    monkeypatch.setattr(mod, "get_llm", lambda *a, **k: llm)
                if hasattr(mod, "get_embeddings"):
                    monkeypatch.setattr(mod, "get_embeddings", lambda *a, **k: emb)
        return cls()

    return _make
