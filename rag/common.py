"""
共通モジュール (common.py)
===========================

このファイルは、8種類のRAG実装すべてで共通して使う部品をまとめたものです。
初心者向けポイント:
    - LLM（大規模言語モデル）とEmbeddings（埋め込みモデル）はOpenAIのAPIを使います。
    - 環境変数 OPENAI_API_KEY にAPIキーを設定しておく必要があります。
    - サンプルドキュメントは全アーキテクチャで共通のものを使い、
      「同じデータに対してアーキテクチャごとに検索・回答の仕方がどう変わるか」を
      比較しやすくしています。
"""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    """
    回答生成に使うLLM（chat model）を作成します。

    temperature=0.0 にしているのは、RAGでは「文書に基づいた再現性のある回答」が
    重要なため、出力のランダム性をできるだけ抑えるためです。
    """
    return ChatOpenAI(model="gpt-4o-mini", temperature=temperature)


def get_embeddings() -> OpenAIEmbeddings:
    """
    文書やクエリをベクトル化するためのEmbeddingsモデルを作成します。
    ベクトル化することで「意味が近い文章」を数値的な距離として比較できます。
    """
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
