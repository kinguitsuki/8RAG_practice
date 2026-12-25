"""処理フロー図・分岐図に書く「処理の名前」と「実際のコード」の対応表。

図(scripts/plot_implementation.py)が使う。matplotlib に依存しないので、
tests/test_measurements.py で「ここに書いた識別子が rag/ のコードに実在するか」を検査できる。

1 つの処理は (列, 行, 種類, 日本語, 英語, コード上の名前)。
種類: llm = LLM 呼び出し / search = 検索 / code = それ以外の処理
矢印は (始点の番号, 終点の番号, 日本語ラベル, 英語ラベル)。
"""

FLOWS = [
    {
        "title": "1. Naive", "module": "naive_rag", "scenario": ["naive"],
        "nodes": [
            (0, 0, "search", "質問で検索", "Search with question", "retriever.invoke"),
            (1, 0, "code", "資料として囲む", "Wrap as evidence", "wrap_context"),
            (2, 0, "llm", "回答", "Answer", "prompt | llm"),
        ],
        "edges": [(0, 1, "", ""), (1, 2, "", "")],
    },
    {
        "title": "2. Multimodal", "module": "multimodal_rag", "scenario": ["multimodal"],
        "nodes": [
            (0, 0, "code", "画像の説明文も登録", "Index captions too", "image_captions"),
            (1, 0, "search", "まとめて検索", "Search both together", "retriever.invoke"),
            (2, 0, "code", "資料として囲む", "Wrap as evidence", "wrap_context"),
            (3, 0, "llm", "回答", "Answer", "prompt | llm"),
        ],
        "edges": [(0, 1, "", ""), (1, 2, "", ""), (2, 3, "", "")],
    },
    {
        "title": "3. HyDE", "module": "hyde_rag", "scenario": ["hyde"],
        "nodes": [
            (0, 0, "llm", "仮の回答を作る", "Hypothetical answer", "hyde_prompt | llm"),
            (1, 0, "code", "仮回答をベクトル化", "Embed that answer", "embed_query"),
            (2, 0, "search", "そのベクトルで検索", "Search by that vector", "similarity_search_by_vector"),
            (3, 0, "code", "資料として囲む", "Wrap as evidence", "wrap_context"),
            (4, 0, "llm", "回答", "Answer", "answer_prompt | llm"),
        ],
        "edges": [(0, 1, "", ""), (1, 2, "", ""), (2, 3, "", ""), (3, 4, "", "")],
    },
    {
        "title": "4. Corrective", "module": "corrective_rag",
        "scenario": ["corrective_ok", "corrective_ng"],
        "nodes": [
            (0, 0, "search", "質問で検索", "Search with question", "retriever.invoke"),
            (1, 0, "llm", "一次回答", "First answer", "answer_prompt | llm"),
            (2, 0, "llm", "自己採点", "Self-grade", "grading_prompt | grading_llm"),
            (3, 0, "llm", "質問を書き換え", "Rewrite question", "rewrite_prompt | llm"),
            (4, 0, "search", "未見の文書を追加", "Add unseen docs", "_search_more"),
            (5, 0, "llm", "再回答", "Answer again", "answer_prompt | llm"),
        ],
        "edges": [
            (0, 1, "", ""), (1, 2, "", ""), (2, 3, "不足", "lacking"),
            (3, 4, "", ""), (4, 5, "", ""),
        ],
    },
    {
        "title": "5. Graph", "module": "graph_rag", "scenario": ["graph"],
        "nodes": [
            (0, 0, "code", "質問中の名前を探す", "Find names in question", "_mentions"),
            (1, 0, "search", "関係をたどる", "Follow the edges", "search_facts"),
            (2, 0, "code", "資料として囲む", "Wrap as evidence", "wrap_context"),
            (3, 0, "llm", "回答", "Answer", "llm.invoke"),
        ],
        "edges": [(0, 1, "", ""), (1, 2, "", ""), (2, 3, "", "")],
    },
    {
        "title": "6. Hybrid", "module": "hybrid_rag", "scenario": ["hybrid"],
        "nodes": [
            (0, 0, "search", "ベクトル検索", "Vector search", "retriever.invoke"),
            (1, 0, "search", "グラフ検索", "Graph search", "graph_rag.search_facts"),
            (2, 0, "code", "それぞれ囲む", "Wrap each result", "wrap_context"),
            (3, 0, "llm", "両方を見て回答", "Answer from both", "prompt | llm"),
        ],
        "edges": [(0, 1, "", ""), (1, 2, "", ""), (2, 3, "", "")],
    },
    {
        "title": "7. Adaptive", "module": "adaptive_rag",
        "scenario": ["adaptive_easy", "adaptive_normal", "adaptive_complex"],
        "nodes": [
            (0, 1, "llm", "難易度を分類", "Classify difficulty", "classify_prompt | llm"),
            (1, 1, "code", "ラベルを確定", "Settle the label", "_parse_level, _is_internal"),
            (2, 0, "llm", "検索せず即答", "Answer, no search", "llm.invoke"),
            (2, 1, "search", "1 回検索", "Search once", "_normal_rag"),
            (3, 1, "llm", "回答", "Answer", "answer_prompt | llm"),
            (2, 2, "llm", "小さな質問に分解", "Split the question", "decompose_prompt | llm"),
            (3, 2, "search", "質問ごとに検索", "Search per sub-question", "_complex_rag"),
            (4, 2, "llm", "まとめて回答", "Answer from all", "answer_prompt | llm"),
        ],
        "edges": [
            (0, 1, "", ""), (1, 2, "簡単", "easy"), (1, 3, "通常", "normal"), (3, 4, "", ""),
            (1, 5, "複雑", "complex"), (5, 6, "", ""), (6, 7, "", ""),
        ],
    },
    {
        "title": "8. Agentic", "module": "agentic_rag",
        "scenario": ["agentic_none", "agentic_one", "agentic_two"],
        "nodes": [
            (0, 0, "llm", "次の行動を決める", "Decide next action", "create_agent"),
            (1, 0, "search", "社内文書を検索", "Search internal docs", "search_internal_docs"),
            (2, 0, "llm", "結果を見て決める", "Look and decide", "create_agent"),
            (3, 0, "search", "Web 検索", "Web search", "web_search"),
            (4, 0, "llm", "回答", "Answer", "create_agent"),
        ],
        "edges": [
            (0, 1, "", ""), (1, 2, "", ""), (2, 3, "", ""), (3, 4, "", ""),
        ],
    },
]

# 状態遷移図。種類に end(終わり)と error(例外で終わる)が加わる。座標は (x, y)。
BRANCHES = [
    {
        "title": ("4. Corrective RAG: 採点で分かれる", "4. Corrective RAG: branches on the grade"),
        "module": "corrective_rag",
        "nodes": [
            (0, 1, "search", "検索", "Search", "retriever.invoke"),
            (1, 1, "llm", "一次回答", "First answer", "answer_prompt | llm"),
            (2, 1, "llm", "自己採点", "Self-grade", "grading_llm"),
            (3, 0, "llm", "書き換え + 追加検索", "Rewrite + search", "_search_more"),
            (4, 1, "llm", "再回答", "Answer again", "answer_prompt | llm"),
            (3, 2, "end", "一次回答を返す", "Return first answer", "return first_answer"),
            (5, 1, "end", "再回答を返す", "Return new answer", "return answer_chain.invoke"),
            (5, 0, "end", "一次回答 + 注を返す", "First answer + a note", "if not extra_docs"),
        ],
        "edges": [
            (0, 1, "", ""), (1, 2, "", ""), (2, 5, "十分", "sufficient"),
            (2, 3, "不足 / 採点の失敗", "lacking / grading failed"),
            (3, 4, "新しい文書あり", "new docs"), (3, 7, "新しい文書なし", "no new docs"),
            (4, 6, "", ""),
        ],
        "runs": [
            ("十分", "sufficient", "corrective_ok"),
            ("不足", "lacking", "corrective_ng"),
            ("採点の失敗", "grading failed", "corrective_error"),
            ("新しい文書なし", "no new docs", "corrective_no_new"),
        ],
    },
    {
        "title": ("7. Adaptive RAG: 難易度で分かれる", "7. Adaptive RAG: branches on difficulty"),
        "module": "adaptive_rag",
        "nodes": [
            (0, 1, "llm", "難易度を分類", "Classify", "classify_prompt | llm"),
            (1, 1, "code", "表記ゆれを吸収", "Normalize label", "_parse_level"),
            (2, 2, "code", "社内の語を含む?", "Internal keyword?", "_is_internal"),
            (3, 1, "search", "1 回検索", "Search once", "_normal_rag"),
            (3, 0, "llm", "分解 + 質問ごとに検索", "Split + search each", "_complex_rag"),
            (4, 2, "llm", "検索せず即答", "Answer, no search", "llm.invoke"),
            (4, 1, "llm", "回答", "Answer", "answer_prompt | llm"),
            (4, 0, "llm", "まとめて回答", "Answer from all", "answer_prompt | llm"),
            (5, 1, "end", "回答を返す", "Return answer", "run"),
        ],
        "edges": [
            (0, 1, "", ""), (1, 2, "簡単", "easy"), (1, 3, "通常 / 想定外の出力", "normal / unexpected"),
            (1, 4, "複雑", "complex"), (2, 5, "いいえ", "no"), (2, 3, "はい", "yes"),
            (3, 6, "", ""), (4, 7, "", ""), (4, 3, "分解が空", "empty split"),
            (5, 8, "", ""), (6, 8, "", ""), (7, 8, "", ""),
        ],
        "runs": [
            ("簡単", "easy", "adaptive_easy"),
            ("簡単だが社内の語あり", "easy, internal word", "adaptive_guard"),
            ("通常", "normal", "adaptive_normal"),
            ("複雑", "complex", "adaptive_complex"),
            ("複雑だが分解が空", "complex, empty split", "adaptive_no_split"),
        ],
    },
    {
        "title": ("8. Agentic RAG: LLM が決めるまで繰り返す", "8. Agentic RAG: loops until the LLM decides"),
        "module": "agentic_rag",
        "nodes": [
            (0, 1, "llm", "次の行動を決める", "Decide next action", "create_agent"),
            (2, 2, "search", "社内文書を検索", "Search internal docs", "search_internal_docs"),
            (2, 0, "search", "Web 検索", "Web search", "web_search"),
            (4, 1, "end", "回答を返す", "Return answer", "messages[-1].content"),
            (0, 0, "error", "例外で止まる", "Stops with an error", "GraphRecursionError"),
        ],
        "edges": [
            (0, 1, "社内の規定", "internal rules"), (1, 0, "", ""),
            (0, 2, "一般・最新の情報", "general / recent"), (2, 0, "", ""),
            (0, 3, "ツールを呼ばない", "calls no tool"),
            (0, 4, "上限 10 を超過", "over the limit of 10"),
        ],
        "runs": [
            ("ツール 0 回", "0 tools", "agentic_none"),
            ("ツール 1 回", "1 tool", "agentic_one"),
            ("ツール 2 回", "2 tools", "agentic_two"),
        ],
    },
]
