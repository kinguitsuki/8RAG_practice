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

from langchain_community.vectorstores import FAISS
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

from rag.common import get_llm, get_embeddings, get_sample_chunks


class AgenticRAG:
    """
    複数のツールを自律的に使い分けるエージェント型RAGです。
    """

    def __init__(self) -> None:
        self.llm = get_llm()
        self.embeddings = get_embeddings()

        chunks = get_sample_chunks()
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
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

        # エージェント用のプロンプト。
        # agent_scratchpad は、エージェントがこれまでに行ったツール呼び出しの
        # 履歴を保持するための必須プレースホルダー。
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "あなたは有能なリサーチアシスタントです。"
                    "必要に応じてツールを使い分けて、日本語で回答してください。"
                    "社内規定に関する質問はsearch_internal_docsを、"
                    "一般的・最新の情報はWeb検索ツールを優先してください。",
                ),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )

        agent = create_tool_calling_agent(self.llm, self.tools, self.prompt)
        # verbose=True にすると、エージェントがどのツールをどんな引数で
        # 呼び出したかがコンソールに表示され、動作の可視化・デバッグに役立つ。
        self.executor = AgentExecutor(agent=agent, tools=self.tools, verbose=True)

    def run(self, question: str) -> str:
        result = self.executor.invoke({"input": question})
        return result["output"]


if __name__ == "__main__":
    rag = AgenticRAG()
    print(rag.run("海外発送ルールと、一般的な国際配送の相場をまとめて教えて"))
