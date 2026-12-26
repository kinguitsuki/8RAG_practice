"""
3. HyDE RAG (Hypothetical Document Embeddings)
=================================================

【概要】
    ユーザーの質問文が短かったり曖昧だったりすると、そのままベクトル化しても
    「本当に欲しい情報」に近いベクトルにならないことがあります。
    HyDEでは、まずLLMに「質問に対する“それらしい仮の回答”」を生成させ、
    その仮回答をベクトル化して検索に使うことで検索精度を上げます。

【処理の流れ】
    1. LLMに質問を渡し、仮の回答(HyDE文書)を生成させる
    2. 仮の回答をベクトル化し、そのベクトルで文書検索する
       （質問そのものではなく、仮回答の「言い回し・語彙」に近い文書を探す）
    3. 検索結果をコンテキストとして、最終的な回答をLLMに生成させる

【向いている用途】
    契約書検索など、質問と文書中の言葉遣いが異なりやすいケース
    （曖昧な法務用語を含む検索など）。
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag.common import (
    CONTEXT_RULE,
    build_vectorstore,
    get_embeddings,
    get_llm,
    get_sample_chunks,
    search_by_vector,
    wrap_context,
)


class HyDERAG:
    """
    「仮の回答」を経由して検索精度を上げるRAGアーキテクチャです。
    """

    def __init__(self, k: int = 3, min_score: float | None = None) -> None:
        self.k = k
        self.min_score = min_score
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        chunks = get_sample_chunks()
        self.vectorstore = build_vectorstore(chunks, self.embeddings)

        # 仮の回答を生成するためのプロンプト。
        # 「簡潔に」と指示するのは、長すぎる仮回答はベクトルがぼやけて
        # 検索精度がかえって落ちることがあるため。
        self.hyde_prompt = ChatPromptTemplate.from_template(
            "次の質問に対する模範解答を、事実関係が多少不正確でもよいので簡潔に作成してください。\n"
            "質問: {question}"
        )

        self.answer_prompt = ChatPromptTemplate.from_template(
            "以下のコンテキストを参考に、質問に日本語で回答してください。\n"
            f"{CONTEXT_RULE}\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {question}"
        )

    def run(self, question: str) -> str:
        # 1. 仮の回答(HyDE文書)を生成する
        hyde_chain = self.hyde_prompt | self.llm | StrOutputParser()
        hypothetical_answer = hyde_chain.invoke({"question": question})

        # 2. 仮の回答をベクトル化し、そのベクトルに近い文書を検索する
        #    （質問文そのままではなく、仮回答の埋め込みで検索するのがHyDEの核心部分）
        query_vector = self.embeddings.embed_query(hypothetical_answer)
        docs = search_by_vector(self.vectorstore, query_vector, self.k, self.min_score)
        context = wrap_context("\n".join(doc.page_content for doc in docs))

        # 3. 検索結果をもとに、最終回答を生成する
        answer_chain = self.answer_prompt | self.llm | StrOutputParser()
        return answer_chain.invoke({"context": context, "question": question})


if __name__ == "__main__":
    rag = HyDERAG()
    print(rag.run("賠償に関する一般的な条項の例を教えて"))
