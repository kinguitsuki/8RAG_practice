"""
4. Corrective RAG (CRAG)
==========================

【概要】
    通常のRAGは「検索して終わり」ですが、Corrective RAGでは
    生成した回答を自己採点(自己検証)し、情報が不足していると判断した場合に
    追加検索を行って回答を修正します。「間違った回答をそのまま返さない」
    ことを重視するアーキテクチャです。

【処理の流れ】
    1. 通常どおり検索し、一次回答を生成する
    2. LLM自身に一次回答の妥当性・十分性を評価させる（自己検証）
    3. 不十分と判断された場合は、クエリを変えて追加検索を行う
    4. 追加情報も含めて最終回答を再生成する

【向いている用途】
    医療相談AIなど、誤った情報や情報不足による誤解を避けたいケース。
"""

import logging
from typing import Literal

from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

from rag.common import get_llm, get_embeddings, get_sample_chunks

logger = logging.getLogger(__name__)


class AnswerGrade(BaseModel):
    """一次回答が質問に対して十分な情報を含んでいるかどうかの判定結果。

    judgment を「十分」「不足」の二値に限定した構造化出力にすることで、
    文字列の部分一致（例: "不足"という語を含まない「十分とは言えません」のような
    表現）による誤判定を防いでいる。
    """

    judgment: Literal["十分", "不足"] = Field(
        description="回答が質問に対して十分な情報を含んでいれば「十分」、"
        "不足していれば「不足」"
    )


class CorrectiveRAG:
    """
    生成した回答を自己検証し、不十分なら追加検索で修正するRAGです。
    """

    def __init__(self) -> None:
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        chunks = get_sample_chunks()
        self.vectorstore = Chroma.from_documents(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        self.answer_prompt = ChatPromptTemplate.from_template(
            "以下のコンテキストを参考に、質問に日本語で回答してください。\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {question}"
        )

        # 自己検証用プロンプト。判定結果は with_structured_output により
        # AnswerGrade (judgment: "十分" | "不足") の構造化出力として受け取る。
        self.grading_prompt = ChatPromptTemplate.from_template(
            "以下の回答が、質問に対して十分な情報を含んでいるかを判定してください。\n\n"
            "質問: {question}\n"
            "回答: {answer}"
        )
        self.grading_llm = self.llm.with_structured_output(AnswerGrade)

    def run(self, question: str) -> str:
        # 1. 通常の検索と一次回答生成
        docs = self.retriever.invoke(question)
        context = "\n".join(doc.page_content for doc in docs)
        answer_chain = self.answer_prompt | self.llm | StrOutputParser()
        first_answer = answer_chain.invoke({"context": context, "question": question})

        # 2. 一次回答を自己検証する（構造化出力で厳密に二値判定する）。
        # 構造化出力の呼び出し自体が失敗した場合や、想定外の値が返ってきた場合は、
        # ログを出した上で安全側（=情報不足とみなす）にフォールバックし、
        # 追加検索を行うようにする。
        grading_chain = self.grading_prompt | self.grading_llm
        try:
            grade_result = grading_chain.invoke(
                {"question": question, "answer": first_answer}
            )
            judgment = grade_result.judgment
            if judgment not in ("十分", "不足"):
                logger.warning(
                    "自己検証の判定結果が想定外の値でした: %r。"
                    "安全側として「不足」扱いにフォールバックします。",
                    judgment,
                )
                judgment = "不足"
        except Exception:
            logger.exception(
                "自己検証（構造化出力）の呼び出しに失敗しました。"
                "安全側として「不足」扱いにフォールバックします。"
            )
            judgment = "不足"

        # 3. 「不足」と判定された場合のみ、クエリを変えて追加検索する
        if judgment == "不足":
            # クエリに「詳細」を付け足すのは簡易的な手法。
            # 実運用では、質問をLLMにリライトさせて多角的なクエリを作るとより効果的。
            extra_docs = self.retriever.invoke(question + " 詳細")
            merged_context = context + "\n" + "\n".join(d.page_content for d in extra_docs)

            # 4. 追加情報を含めて最終回答を再生成する
            return answer_chain.invoke({"context": merged_context, "question": question})

        return first_answer


if __name__ == "__main__":
    rag = CorrectiveRAG()
    print(rag.run("海外発送の条件をまとめて教えて"))
