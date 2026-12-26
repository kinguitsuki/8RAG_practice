"""
6. Hybrid RAG
===============

【概要】
    ベクトル検索（意味的な類似度）とグラフ検索（実体同士の関係）を
    組み合わせるアーキテクチャです。ベクトル検索は「似た文章」を、
    グラフ検索は「構造化された事実」を補完し合うため、
    片方だけでは拾いきれない情報を両方でカバーできます。

【処理の流れ】
    1. 質問に対してベクトル検索で関連文書を取得する
    2. 同じ質問に対してグラフ検索で関係情報（トリプル）を取得する
    3. 両方の結果を1つのコンテキストにまとめてLLMに回答させる

【向いている用途】
    新薬研究（論文の類似検索＋化合物同士の関係探索）など、
    非構造データと構造化データの両方を扱うケース。
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag.common import (
    CONTEXT_RULE,
    build_retriever,
    build_vectorstore,
    get_embeddings,
    get_llm,
    get_sample_chunks,
    wrap_context,
)
from rag.graph_rag import GraphRAG


class HybridRAG:
    """
    ベクトル検索とグラフ検索を併用するRAGです。
    """

    def __init__(self, k: int = 3, min_score: float | None = None) -> None:
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        chunks = get_sample_chunks()
        self.vectorstore = build_vectorstore(chunks, self.embeddings)
        self.retriever = build_retriever(self.vectorstore, self.embeddings, k, min_score)

        # グラフ検索部分は GraphRAG クラスをそのまま再利用する。
        # （アーキテクチャを部品として組み合わせられることを示す狙いもある）
        self.graph_rag = GraphRAG()

        self.prompt = ChatPromptTemplate.from_template(
            "以下は、文書検索の結果とナレッジグラフから得られた関係情報です。\n"
            "両方を踏まえて質問に日本語で回答してください。\n"
            f"{CONTEXT_RULE}\n\n"
            "【文書検索の結果】\n{vector_context}\n\n"
            "【グラフの関係情報】\n{graph_context}\n\n"
            "質問: {question}"
        )

    def run(self, question: str) -> str:
        # 1. ベクトル検索
        docs = self.retriever.invoke(question)
        vector_context = wrap_context("\n".join(doc.page_content for doc in docs))

        # 2. グラフ検索（質問に含まれるノードから関係を辿る）
        graph_context = wrap_context(self.graph_rag.search_facts(question))

        # 3. 両方のコンテキストを合わせてLLMに回答させる
        chain = self.prompt | self.llm | StrOutputParser()
        return chain.invoke(
            {
                "vector_context": vector_context,
                "graph_context": graph_context,
                "question": question,
            }
        )


if __name__ == "__main__":
    rag = HybridRAG()
    print(rag.run("製品Aの仕様を教えて"))
