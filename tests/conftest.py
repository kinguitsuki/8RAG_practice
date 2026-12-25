"""テスト用の部品。API キー・Ollama・faiss が無くても、各 RAG の検索の流れを確かめられる。

考え方: LLM は「受け取ったプロンプトをそのまま返す偽物」に差し替える。
そうすると、回答の文字列を見れば「どの文書が根拠として LLM に渡ったか」が分かる。
= RAG の肝である検索(どの文書を拾うか)を、LLM の気まぐれなしで検査できる。
"""
import math
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, List, Optional

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).parent.parent))


class BigramEmbeddings(Embeddings):
    """文字 2 文字組(bigram)の出現数をベクトルにする、決定的な埋め込み。
    意味ではなく文字面の近さで検索されるが、テストには十分で、毎回同じ結果になる。

    添字は zlib.crc32 で決める。組み込みの hash(str) はプロセスごとに値が変わるため、
    テストがたまに失敗し、図も再現しなくなる。
    DIM は、別々の 2 文字組が同じ添字に重なって偽の類似度が出にくい大きさにしている。

    ベクトルは長さ 1 にそろえる。FAISS(LangChain の既定)は L2 距離、インメモリ実装は
    コサイン類似度で並べるので、長さがそろっていないと、どちらを使うかで検索結果が変わる。"""

    DIM = 65536

    def counts(self, text: str) -> List[float]:
        """長さをそろえる前の、出現数そのもの。"""
        v = [0.0] * self.DIM
        for i in range(len(text) - 1):
            v[zlib.crc32(text[i : i + 2].encode("utf-8")) % self.DIM] += 1.0
        return v

    def _vec(self, text: str) -> List[float]:
        v = self.counts(text)
        length = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / length for x in v]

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


# テスト用の文書 12 件。検索件数(k=1〜2)より十分多くして、
# 「何を検索しても正解が混ざる」ことで通ってしまう偽陽性を防ぐ。
CORPUS = {
    "returns": "返品ポリシー: 未開封であれば商品到着から30日以内に返金可能です。",
    "overseas": "海外発送は一部地域のみ対応しています。関税・輸入税は購入者負担です。",
    "product_a": "製品AはIP67の防水性能を持ち、バッテリー容量は3000mAhです。",
    "postage": "送料は国内一律500円、10000円以上のご購入で送料無料になります。",
    "warranty": "保証期間はお買い上げ日から1年間で、自然故障の修理が対象になります。",
    "payment": "お支払いはクレジットカード、銀行振込、代金引換から選べます。",
    "points": "ポイントは100円につき1点たまり、次回の会計で使えます。",
    "support": "サポート窓口の営業時間は平日9時から18時までとなっています。",
    "product_b": "製品Bは重さ120gの軽量モデルで、色は白と黒の2種類です。",
    "gift": "ギフト包装は1点につき300円で承り、メッセージカードも付けられます。",
    "account": "パスワードを忘れたときは、ログイン画面から再設定メールを送れます。",
    "store": "実店舗は東京と大阪にあり、在庫の取り寄せにも応じています。",
}


def corpus_documents() -> List[Document]:
    return [Document(page_content=text, metadata={"id": key}) for key, text in CORPUS.items()]


def found(prompt: str) -> List[str]:
    """プロンプトに含まれる文書の id を、出現回数の分だけ並べて返す。
    集合ではなくリストなので、余計な文書も重複も検出できる。"""
    return sorted(key for key, text in CORPUS.items() for _ in range(prompt.count(text)))


@pytest.fixture
def make_rag(monkeypatch):
    """make_rag(クラス, responder=None, structured=None, **kwargs) で、
    偽 LLM・偽埋め込み・テスト用文書の RAG を作る。kwargs はクラスに渡す(k など)。"""

    def _make(cls, responder=None, structured=None, **kwargs):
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
                if hasattr(mod, "get_sample_chunks"):
                    monkeypatch.setattr(mod, "get_sample_chunks", corpus_documents)
        return cls(**kwargs)

    return _make
