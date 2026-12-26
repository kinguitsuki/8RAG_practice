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
    3. 不十分と判断された場合は、質問を書き換えて、まだ見ていない文書を追加検索する
    4. 追加情報も含めて最終回答を再生成する

【向いている用途】
    社内FAQなど、1回の検索では情報が足りないことがあるケース。
    採点するのも同じLLMなので、誤答をなくせるわけではありません。医療・金融のように
    誤りの影響が大きい用途では、これだけに頼らず人による確認などが別途必要です。
"""

import logging
from typing import Literal

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

from rag.common import (
    CONTEXT_RULE,
    build_retriever,
    build_vectorstore,
    get_embeddings,
    get_llm,
    get_sample_chunks,
    search,
    wrap_context,
)

logger = logging.getLogger(__name__)


class AnswerGrade(BaseModel):
    """一次回答が質問に対して十分な情報を含んでいるかどうかの判定結果。

    judgment を「十分」「不足」の二値に限定した構造化出力にすることで、
    文字列の部分一致（例: "不足"という語を含まない「十分とは言えません」のような
    表現）による誤判定を防いでいる。
    """

    judgment: Literal["十分", "不足"] = Field(
        description="回答が資料に裏付けられ、質問に対して十分な情報を含んでいれば「十分」、"
        "資料に無い内容を含むか、情報が不足していれば「不足」"
    )


class CorrectiveRAG:
    """
    生成した回答を自己検証し、不十分なら追加検索で修正するRAGです。
    """

    def __init__(self, k: int = 3, min_score: float | None = None) -> None:
        self.k = k
        self.min_score = min_score
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        chunks = get_sample_chunks()
        self.vectorstore = build_vectorstore(chunks, self.embeddings)
        self.retriever = build_retriever(self.vectorstore, self.embeddings, k, min_score)

        self.answer_prompt = ChatPromptTemplate.from_template(
            "以下のコンテキストを参考に、質問に日本語で回答してください。\n"
            f"{CONTEXT_RULE}\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {question}"
        )

        # 自己検証用プロンプト。判定結果は with_structured_output により
        # AnswerGrade (judgment: "十分" | "不足") の構造化出力として受け取る。
        self.grading_prompt = ChatPromptTemplate.from_template(
            "以下の回答が、コンテキストに裏付けられ、かつ質問に対して十分な情報を"
            "含んでいるかを判定してください。\n"
            f"{CONTEXT_RULE}\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {question}\n"
            "回答: {answer}"
        )
        self.grading_llm = self.llm.with_structured_output(AnswerGrade)

        # 追加検索用に、質問を別の言い方へ書き換えるプロンプト。
        self.rewrite_prompt = ChatPromptTemplate.from_template(
            "次の質問で文書を検索しましたが、情報が足りませんでした。"
            "同じ意図のまま、同義語や具体的な語を使った別の検索文に書き換えてください。"
            "検索文だけを1行で出力してください。\n\n"
            "質問: {question}"
        )

    def _search_more(self, question: str, seen_docs: list[Document]) -> list[Document]:
        """
        質問を書き換えて検索し、まだ見ていない文書だけを最大 k 件返す。

        一次検索と同じ文書が上位に並んでも新しい文書が残るよう、既に見た件数だけ
        多めに取ってから重複を除く。
        """
        rewrite_chain = self.rewrite_prompt | self.llm | StrOutputParser()
        query = rewrite_chain.invoke({"question": question}).strip() or question

        seen = {doc.page_content for doc in seen_docs}
        new_docs = []
        candidates = search(
            self.vectorstore, self.embeddings, query, self.k + len(seen_docs), self.min_score
        )
        for doc in candidates:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                new_docs.append(doc)
        return new_docs[: self.k]

    def run(self, question: str) -> str:
        # 1. 通常の検索と一次回答生成
        docs = self.retriever.invoke(question)
        context = wrap_context("\n".join(doc.page_content for doc in docs))
        answer_chain = self.answer_prompt | self.llm | StrOutputParser()
        first_answer = answer_chain.invoke({"context": context, "question": question})

        # 2. 一次回答を自己検証する（構造化出力で厳密に二値判定する）。
        # 構造化出力の呼び出し自体が失敗した場合や、想定外の値が返ってきた場合は、
        # ログを出した上で安全側（=情報不足とみなす）にフォールバックし、
        # 追加検索を行うようにする。
        grading_chain = self.grading_prompt | self.grading_llm
        try:
            grade_result = grading_chain.invoke(
                {"context": context, "question": question, "answer": first_answer}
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

        # 3. 「不足」と判定された場合のみ、質問を書き換えて追加検索する
        if judgment == "不足":
            extra_docs = self._search_more(question, docs)
            if not extra_docs:
                # 新しい根拠が無いまま再生成しても同じ回答になるだけなので、
                # 「不足」と判定されたことを添えて一次回答を返す。
                return first_answer + "\n(注: 自己採点は「不足」でしたが、追加の資料は見つかりませんでした)"
            merged_context = wrap_context(
                "\n".join(d.page_content for d in docs + extra_docs)
            )

            # 4. 追加情報を含めて最終回答を再生成する
            return answer_chain.invoke({"context": merged_context, "question": question})

        return first_answer


if __name__ == "__main__":
    rag = CorrectiveRAG()
    print(rag.run("海外発送の条件をまとめて教えて"))
