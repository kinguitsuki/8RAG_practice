"""
共通モジュール (common.py)
===========================

このファイルは、8種類のRAG実装すべてで共通して使う部品をまとめたものです。
初心者向けポイント:
    - LLM（大規模言語モデル）とEmbeddings（埋め込みモデル）は、環境変数 LLM_PROVIDER
      によって OpenAI と ローカルのOllama を切り替えられます。
        - LLM_PROVIDER=openai (デフォルト): OpenAIのAPIを使う。OPENAI_API_KEYが必要。
        - LLM_PROVIDER=ollama: Docker等で動かすローカルのOllamaサーバーを使う。
          APIキー不要で、Docker Composeだけで完結して動作確認できる。
    - サンプルドキュメントは全アーキテクチャで共通のものを使い、
      「同じデータに対してアーキテクチャごとに検索・回答の仕方がどう変わるか」を
      比較しやすくしています。
"""

import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# デフォルトのOllamaモデル。
# llama3.1 はツール呼び出し(tool calling)に対応しているため、AgenticRAGでも動作する。
DEFAULT_OLLAMA_MODEL = "llama3.1"
DEFAULT_OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"


def _get_provider() -> str:
    return os.getenv("LLM_PROVIDER", "openai").lower()


def get_llm(temperature: float = 0.0):
    """
    回答生成に使うLLM（chat model）を作成します。

    temperature=0.0 にしているのは、RAGでは「文書に基づいた再現性のある回答」が
    重要なため、出力のランダム性をできるだけ抑えるためです。

    環境変数 LLM_PROVIDER=ollama の場合は、OpenAIの代わりにローカルのOllamaサーバー
    (環境変数 OLLAMA_BASE_URL, デフォルト http://localhost:11434) を使います。
    """
    if _get_provider() == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)


def get_embeddings():
    """
    文書やクエリをベクトル化するためのEmbeddingsモデルを作成します。
    ベクトル化することで「意味が近い文章」を数値的な距離として比較できます。

    環境変数 LLM_PROVIDER=ollama の場合は、ローカルのOllamaの埋め込みモデルを使います。
    """
    if _get_provider() == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", DEFAULT_OLLAMA_EMBEDDING_MODEL),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model="text-embedding-3-small")


def get_sample_documents() -> list[Document]:
    """
    デモ用のサンプルドキュメント（社内 FAQ のようなもの）を返します。
    実際のプロジェクトでは、ここをPDF・DB・Webページなどからの読み込みに置き換えます。
    """
    return [
        Document(
            page_content="返品ポリシー: 未開封であれば商品到着から30日以内に返金可能です。",
            metadata={"category": "returns"},
        ),
        Document(
            page_content="海外発送は一部地域のみ対応しています。関税・輸入税は購入者負担です。",
            metadata={"category": "shipping"},
        ),
        Document(
            page_content="製品AはIP67の防水性能を持ち、バッテリー容量は3000mAhです。",
            metadata={"category": "product"},
        ),
        Document(
            page_content="送料は国内一律500円、10000円以上のご購入で送料無料になります。",
            metadata={"category": "shipping"},
        ),
    ]


def get_sample_chunks() -> list[Document]:
    """
    サンプルドキュメントを検索しやすい大きさに分割（チャンク化）します。

    chunk_size=300, chunk_overlap=30 という設定は「文脈が途中で切れて
    意味が失われるのを防ぎつつ、検索の粒度を細かく保つ」ための一般的な
    バランス値です。実データでは文書の性質に応じて調整してください。
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    return splitter.split_documents(get_sample_documents())


def build_vectorstore(documents: list[Document], embeddings):
    """
    ベクトルストアを作ります。通常は FAISS を使い、FAISS が入っていない環境
    (ライブラリ未導入・読み込み不可)では、LangChain 標準のインメモリ実装に自動で切り替えます。

    どちらも `as_retriever()` と `similarity_search_by_vector()` が同じように使えるので、
    各 RAG のコードはストアの種類を意識しなくて済みます。
    """
    try:
        from langchain_community.vectorstores import FAISS

        return FAISS.from_documents(documents, embeddings)
    except ImportError:
        from langchain_core.vectorstores import InMemoryVectorStore

        return InMemoryVectorStore.from_documents(documents, embeddings)
