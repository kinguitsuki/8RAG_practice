"""
7. Adaptive RAG
=================

【概要】
    すべての質問に同じ処理（同じコスト）をかけるのは非効率です。
    Adaptive RAGでは、質問の難易度・種類をまず分類し、
    それに応じて検索戦略を切り替えます。
        - 簡単な質問   -> 検索せず即答（コスト最小）
        - 通常の質問   -> 通常のRAG（Naive RAG相当）
        - 複雑な質問   -> 質問を分解して複数回検索・統合

【処理の流れ】
    1. LLMに質問の難易度を分類させる（簡単 / 通常 / 複雑）
    2. 分類結果に応じて処理を分岐する
    3. それぞれの戦略で回答を生成する

【向いている用途】
    ECサイトのカスタマーサポートなど、簡単な質問（送料は？）から
    複雑な質問（複数条件の比較）まで幅広く扱うケース。
"""

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag.common import get_llm, get_embeddings, get_sample_chunks


class AdaptiveRAG:
    """
    質問の難易度に応じて検索・回答の戦略を切り替えるRAGです。
    """

    # 分類ラベルを定数化しておくことで、タイプミスによる分岐漏れを防ぐ。
    EASY = "簡単"
    NORMAL = "通常"
    COMPLEX = "複雑"

    def __init__(self) -> None:
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        chunks = get_sample_chunks()
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        self.classify_prompt = ChatPromptTemplate.from_template(
            "次の質問の難易度を分類してください。"
            f"出力は必ず「{self.EASY}」「{self.NORMAL}」「{self.COMPLEX}」のいずれか1語のみとしてください。\n"
            f"- {self.EASY}: 単純な事実確認で、検索しなくてもすぐ答えられる一般的な質問\n"
            f"- {self.NORMAL}: 文書を1回検索すれば答えられる質問\n"
            f"- {self.COMPLEX}: 複数の観点をまとめる必要がある、比較・要約を含む質問\n\n"
            "質問: {question}"
        )

        self.answer_prompt = ChatPromptTemplate.from_template(
            "以下のコンテキストを参考に、質問に日本語で回答してください。\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {question}"
        )

        self.decompose_prompt = ChatPromptTemplate.from_template(
            "次の質問を、検索しやすい2〜3個の小さな質問に分解してください。"
            "1行に1つ、番号なしで出力してください。\n\n"
            "質問: {question}"
        )

    def _classify(self, question: str) -> str:
        chain = self.classify_prompt | self.llm | StrOutputParser()
        return chain.invoke({"question": question}).strip()

    def _normal_rag(self, question: str) -> str:
        docs = self.retriever.invoke(question)
        context = "\n".join(doc.page_content for doc in docs)
        chain = self.answer_prompt | self.llm | StrOutputParser()
        return chain.invoke({"context": context, "question": question})

    def _complex_rag(self, question: str) -> str:
        # 複雑な質問は、まず小さな質問に分解してから個別に検索する。
        # こうすることで、1回の検索では拾いきれない複数の論点を網羅しやすくなる。
        decompose_chain = self.decompose_prompt | self.llm | StrOutputParser()
        sub_questions_text = decompose_chain.invoke({"question": question})
        sub_questions = [q.strip() for q in sub_questions_text.splitlines() if q.strip()]

        contexts = []
        for sub_q in sub_questions:
            docs = self.retriever.invoke(sub_q)
            contexts.extend(doc.page_content for doc in docs)

        merged_context = "\n".join(contexts)
        chain = self.answer_prompt | self.llm | StrOutputParser()
        return chain.invoke({"context": merged_context, "question": question})

    def run(self, question: str) -> str:
        level = self._classify(question)

        if level == self.EASY:
            # 検索せず、LLMの一般知識だけで即答する（コスト最小）
            return self.llm.invoke(f"次の質問に簡潔に日本語で答えてください: {question}").content
        elif level == self.COMPLEX:
            return self._complex_rag(question)
        else:
            # 分類結果が想定外の文字列だった場合も、通常RAGにフォールバックする
            return self._normal_rag(question)


if __name__ == "__main__":
    rag = AdaptiveRAG()
    print(rag.run("送料はいくらですか？"))
    print(rag.run("返品条件と海外発送条件を比較してまとめて"))
