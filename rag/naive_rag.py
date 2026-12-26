"""
1. Naive RAG
=============

【概要】
    もっともシンプルなRAG。ユーザーの質問をベクトル化し、
    ベクトルDB（ここではFAISS。無ければ標準のインメモリ実装）から類似度の高い文書を検索し、
    その文書をコンテキストとしてLLMに渡して回答を生成します。

【処理の流れ】
    1. ドキュメントをチャンク分割してベクトルDBに登録する
    2. 質問をベクトル化し、類似文書を検索する
    3. 検索結果をプロンプトに埋め込み、LLMに回答させる

【向いている用途】
    社内FAQボットなど、質問と回答がシンプルに1対1で対応するケース。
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


class NaiveRAG:
    """
    最も基本的なRAGアーキテクチャ。
    「検索してからLLMに渡す」という、RAGの最小構成を理解するためのクラスです。
    """

    def __init__(self, k: int = 3, min_score: float | None = None) -> None:
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        # チャンク化したドキュメントをベクトルDB(FAISS)に登録する。
        # FAISSはインメモリで動くので、デモや小規模用途に向いている。
        chunks = get_sample_chunks()
        self.vectorstore = build_vectorstore(chunks, self.embeddings)

        # k=3: 上位3件の関連文書を取得する設定。多すぎるとノイズが増え、
        # 少なすぎると必要な情報が欠落するため、まずは3件程度から調整するのが一般的。
        # min_score を指定すると、上位3件でも類似度がそれ未満の文書は渡さない(既定は下限なし)。
        self.retriever = build_retriever(self.vectorstore, self.embeddings, k, min_score)

        self.prompt = ChatPromptTemplate.from_template(
            "以下のコンテキストのみを参考に、質問に日本語で回答してください。\n"
            "コンテキストに答えがない場合は「情報がありません」と答えてください。\n"
            f"{CONTEXT_RULE}\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {question}"
        )

    def run(self, question: str) -> str:
        """
        質問を受け取り、検索結果をもとに回答を生成して返します。
        """
        # 1. 類似文書を検索する
        docs = self.retriever.invoke(question)

        # 2. 検索結果を1つのテキストにまとめる（コンテキストとして使う）
        context = wrap_context("\n".join(doc.page_content for doc in docs))

        # 3. プロンプトを組み立ててLLMに渡し、回答を生成する
        chain = self.prompt | self.llm | StrOutputParser()
        return chain.invoke({"context": context, "question": question})


if __name__ == "__main__":
    rag = NaiveRAG()
    print(rag.run("海外発送の条件を教えて"))
