"""
7. Adaptive RAG
=================

【概要】
    すべての質問に同じ処理（同じコスト）をかけるのは非効率です。
    Adaptive RAGでは、質問の難易度・種類をまず分類し、
    それに応じて検索戦略を切り替えます。
        - 簡単な質問   -> 検索せず即答（コスト最小。挨拶や一般常識だけ）
        - 通常の質問   -> 通常のRAG（Naive RAG相当）
        - 複雑な質問   -> 質問を分解して複数回検索・統合

【処理の流れ】
    1. LLMに質問の難易度を分類させる（簡単 / 通常 / 複雑）
    2. 分類結果に応じて処理を分岐する
    3. それぞれの戦略で回答を生成する

【向いている用途】
    ECサイトのカスタマーサポートなど、1回の検索で済む質問（送料は？）から
    複雑な質問（複数条件の比較）まで幅広く扱うケース。

【制限】
    「簡単」と分類されると検索しないため、社内事項の質問がここに入ると、
    LLM が根拠なしに答えてしまいます。分類プロンプトで社内事項を除いたうえで、
    INTERNAL_KEYWORDS の語を含む質問は分類結果にかかわらず必ず検索します。
    ただしキーワードは有限なので、載っていない言い方の社内質問は漏れる可能性があります。
    実データで使うときは語を足すか、「簡単」の分岐自体をなくしてください。
"""

import re
import unicodedata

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


class AdaptiveRAG:
    """
    質問の難易度に応じて検索・回答の戦略を切り替えるRAGです。
    """

    # 分類ラベルを定数化しておくことで、タイプミスによる分岐漏れを防ぐ。
    EASY = "簡単"
    NORMAL = "通常"
    COMPLEX = "複雑"

    # これらを含む質問は社内事項とみなし、「簡単」と分類されても必ず検索する。
    INTERNAL_KEYWORDS = (
        "返品", "返金", "交換", "キャンセル", "送料", "発送", "配送", "関税",
        "製品", "商品", "注文", "購入", "支払", "保証", "在庫", "価格", "料金",
        "防水", "バッテリー", "社内", "当社", "御社", "規定", "ポリシー",
    )

    def __init__(self, k: int = 3, min_score: float | None = None) -> None:
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        chunks = get_sample_chunks()
        self.vectorstore = build_vectorstore(chunks, self.embeddings)
        self.retriever = build_retriever(self.vectorstore, self.embeddings, k, min_score)

        self.classify_prompt = ChatPromptTemplate.from_template(
            "次の質問の難易度を分類してください。"
            f"出力は必ず「{self.EASY}」「{self.NORMAL}」「{self.COMPLEX}」のいずれか1語のみとしてください。\n"
            f"- {self.EASY}: 挨拶や一般常識など、自社の商品・規定・手続きに関係しない質問\n"
            f"- {self.NORMAL}: 文書を1回検索すれば答えられる質問（自社に関する単純な事実確認を含む）\n"
            f"- {self.COMPLEX}: 複数の観点をまとめる必要がある、比較・要約を含む質問\n\n"
            "質問: {question}"
        )

        self.answer_prompt = ChatPromptTemplate.from_template(
            "以下のコンテキストを参考に、質問に日本語で回答してください。\n"
            f"{CONTEXT_RULE}\n\n"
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
        level = self._parse_level(chain.invoke({"question": question}))
        if level == self.EASY and self._is_internal(question):
            return self.NORMAL
        return level

    @classmethod
    def _parse_level(cls, text: str) -> str:
        """
        LLMの出力をラベルに直す。「複雑。」「「複雑」」「難易度: 複雑です」のような表記ゆれは
        吸収するが、「簡単ではない」のような文を部分一致で「簡単」と誤読しないよう、
        記号を除いた1行目の全体が決まった形のときだけ採用する。それ以外は通常とみなす。
        """
        lines = [
            line
            for raw in unicodedata.normalize("NFKC", text).splitlines()
            if (line := re.sub(r"[\W_]+", "", raw))
        ]
        labels = "|".join((cls.EASY, cls.NORMAL, cls.COMPLEX))
        match = re.fullmatch(
            rf"(?:(?:この質問の)?(?:難易度|分類|回答|出力)は?)?({labels})(?:な質問)?(?:です)?",
            lines[0] if lines else "",
        )
        return match.group(1) if match else cls.NORMAL

    @classmethod
    def _is_internal(cls, question: str) -> bool:
        text = unicodedata.normalize("NFKC", question)
        return any(word in text for word in cls.INTERNAL_KEYWORDS)

    def _normal_rag(self, question: str) -> str:
        docs = self.retriever.invoke(question)
        context = wrap_context("\n".join(doc.page_content for doc in docs))
        chain = self.answer_prompt | self.llm | StrOutputParser()
        return chain.invoke({"context": context, "question": question})

    def _complex_rag(self, question: str) -> str:
        # 複雑な質問は、まず小さな質問に分解してから個別に検索する。
        # こうすることで、1回の検索では拾いきれない複数の論点を網羅しやすくなる。
        decompose_chain = self.decompose_prompt | self.llm | StrOutputParser()
        sub_questions_text = decompose_chain.invoke({"question": question})
        # 記号だけの行(「-」など)は検索語にならないので除く。
        sub_questions = [
            q.strip() for q in sub_questions_text.splitlines() if re.search(r"\w", q)
        ]
        if not sub_questions:
            # 分解に失敗したら、根拠なしで答えさせず、元の質問で通常RAGを行う。
            return self._normal_rag(question)

        contexts: dict[str, None] = {}  # 順序を保った重複除去
        for sub_q in sub_questions:
            docs = self.retriever.invoke(sub_q)
            contexts.update(dict.fromkeys(doc.page_content for doc in docs))

        merged_context = wrap_context("\n".join(contexts))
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
