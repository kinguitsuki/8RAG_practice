"""
2. Multimodal RAG
===================

【概要】
    テキストだけでなく、画像の説明文・図面のキャプションなど、
    複数の種類（モダリティ）の情報を1つの検索対象として統合します。

    ※ 本来は画像そのものをCLIPなどでベクトル化しますが、このサンプルでは
      「画像を説明したテキスト（キャプション）」を追加データとして扱うことで、
      複雑な画像処理ライブラリなしに考え方を体験できるようにしています。

【処理の流れ】
    1. 通常のテキスト文書 + 画像キャプション文書をまとめてベクトルDBに登録する
    2. 質問に対して、モダリティを問わず関連度の高い情報を検索する
    3. 検索結果をコンテキストとしてLLMに回答させる

【向いている用途】
    製造業のトラブルシューティング（写真の説明＋マニュアル＋FAQを横断検索する）。
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from rag.common import (
    CONTEXT_RULE,
    build_retriever,
    build_vectorstore,
    get_embeddings,
    get_llm,
    get_sample_chunks,
    wrap_context,
)


class MultimodalRAG:
    """
    テキストと画像キャプションなど、複数モダリティの文書を
    同じベクトル空間で横断検索するクラスです。
    """

    def __init__(self, k: int = 4, min_score: float | None = None) -> None:
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        # 画像を説明したテキスト（本来は画像ベクトルを別途扱うが、
        # ここでは簡略化のためキャプションテキストとして追加する）
        image_captions = [
            Document(
                page_content="製品Aの背面図の説明: USB-Cポートは本体下部中央に配置されている。",
                metadata={"category": "image_caption", "source": "product_a_back.png"},
            ),
        ]

        # 通常のテキストチャンクと画像キャプションを1つのコレクションにまとめる。
        # こうすることで「テキストの根拠」と「画像の根拠」を区別せず横断検索できる。
        all_chunks = get_sample_chunks() + image_captions
        self.vectorstore = build_vectorstore(all_chunks, self.embeddings)
        self.retriever = build_retriever(self.vectorstore, self.embeddings, k, min_score)

        self.prompt = ChatPromptTemplate.from_template(
            "以下は、テキスト文書と画像の説明文（キャプション）が混在したコンテキストです。\n"
            "情報源の種類を意識しつつ、質問に日本語で回答してください。\n"
            f"{CONTEXT_RULE}\n\n"
            "コンテキスト:\n{context}\n\n"
            "質問: {question}"
        )

    def run(self, question: str) -> str:
        docs = self.retriever.invoke(question)
        context = wrap_context("\n".join(doc.page_content for doc in docs))
        chain = self.prompt | self.llm | StrOutputParser()
        return chain.invoke({"context": context, "question": question})


if __name__ == "__main__":
    rag = MultimodalRAG()
    print(rag.run("USB-Cポートはどこにありますか？"))
