"""
8. Agentic RAG
================

【概要】
    LLM自身に「エージェント」として振る舞わせ、
    「社内文書を検索するツール」「Web検索するツール」など
    複数のツールの中から、必要なものを自律的に選んで実行させるアーキテクチャです。
    単純なRAGと違い、1つの質問に対して複数回のツール呼び出しを
    LLMが自分で計画・実行します。

【処理の流れ】
    1. 「社内文書検索」「Web検索」などのツールを定義する
    2. LLMにツール一覧と質問を渡し、エージェントとして実行させる
    3. エージェントは必要に応じてツールを呼び出し、最終回答をまとめる

【向いている用途】
    マーケット調査（社内DB＋Web検索を組み合わせて調査結果をまとめる）など、
    1つの検索手段では完結しないタスク。

【注意】
    Web検索ツール(DuckDuckGoSearchRun)は外部ネットワークアクセスを行います。
    実行環境やレート制限に注意してください。
"""

from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent
from langchain_core.tools import tool

from rag.common import get_llm, get_embeddings, get_sample_chunks, build_vectorstore


class AgenticRAG:
    """
    複数のツールを自律的に使い分けるエージェント型RAGです。
    """

    def __init__(self) -> None:
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        chunks = get_sample_chunks()
        self.vectorstore = build_vectorstore(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        # @tool デコレータでPython関数をそのままLLMが呼び出せる「ツール」に変換する。
        # docstring(説明文)はLLMがツールを選ぶ判断材料になるため、明確に書くことが重要。
        @tool
        def search_internal_docs(query: str) -> str:
            """社内ドキュメント（返品・配送・製品仕様など）を検索する。社内の規定に関する質問に使う。"""
            docs = self.retriever.invoke(query)
            return "\n".join(doc.page_content for doc in docs)

        web_search = DuckDuckGoSearchRun(
            description="一般的な最新情報や、社内ドキュメントにない情報をWeb検索する。"
        )

        self.tools = [search_internal_docs, web_search]

        # LangChain 1.x では create_agent がツール呼び出しのループ(考える→ツールを呼ぶ→
        # 結果を見る→…→最終回答)を丸ごと作る。旧 AgentExecutor の後継。
        # system_prompt は、どのツールをいつ使うかの方針を LLM に伝える。
        self.agent = create_agent(
            self.llm,
            self.tools,
            system_prompt=(
                "あなたは有能なリサーチアシスタントです。"
                "必要に応じてツールを使い分けて、日本語で回答してください。"
                "社内規定に関する質問はsearch_internal_docsを、"
                "一般的・最新の情報はWeb検索ツールを優先してください。"
            ),
        )

    def run(self, question: str, verbose: bool = True) -> str:
        result = self.agent.invoke({"messages": [("human", question)]})
        messages = result["messages"]
        if verbose:
            # どのツールをどんな引数で呼んだかを表示する(動作の可視化・デバッグ用)
            for m in messages:
                for call in getattr(m, "tool_calls", None) or []:
                    print(f"  [tool] {call['name']}({call['args']})")
        return messages[-1].content


if __name__ == "__main__":
    rag = AgenticRAG()
    print(rag.run("海外発送ルールと、一般的な国際配送の相場をまとめて教えて"))
