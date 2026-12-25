"""
main.py
========
8種類のRAGアーキテクチャをまとめて実行するデモスクリプトです。

事前準備 (OpenAIを使う場合):
    1. `pip install -r requirements.txt` で依存パッケージをインストールする
    2. 環境変数 OPENAI_API_KEY にOpenAIのAPIキーを設定する
       (例: Windows PowerShellの場合 `$env:OPENAI_API_KEY = "sk-..."`)

事前準備 (OpenAIを使わずローカルのOllamaで動かす場合):
    1. 環境変数 LLM_PROVIDER=ollama を設定する
    2. `docker compose up` でOllamaサーバーとこのアプリをまとめて起動する
       (詳細はREADME.mdを参照)

実行方法:
    python main.py
"""

import os

from rag.common import get_provider
from rag.naive_rag import NaiveRAG
from rag.multimodal_rag import MultimodalRAG
from rag.hyde_rag import HyDERAG
from rag.corrective_rag import CorrectiveRAG
from rag.graph_rag import GraphRAG
from rag.hybrid_rag import HybridRAG
from rag.adaptive_rag import AdaptiveRAG
from rag.agentic_rag import AgenticRAG


def main() -> None:
    if get_provider() == "openai" and not os.getenv("OPENAI_API_KEY"):
        print(
            "環境変数 OPENAI_API_KEY が設定されていません。設定するか、"
            "LLM_PROVIDER=ollama を設定してローカルのOllamaを使ってください。"
        )
        return

    question = "海外発送の条件と製品Aの仕様を教えて"

    # ここではクラスを並べるだけにして、生成は下の try の中で行う。
    # 生成時にも埋め込みAPIの呼び出しなどで失敗しうるため。
    demos = [
        ("1. Naive RAG", NaiveRAG, question),
        ("2. Multimodal RAG", MultimodalRAG, "USB-Cポートはどこにありますか？"),
        ("3. HyDE RAG", HyDERAG, question),
        ("4. Corrective RAG", CorrectiveRAG, question),
        ("5. Graph RAG", GraphRAG, "製品Aの特性について教えて"),
        ("6. Hybrid RAG", HybridRAG, "製品Aの仕様を教えて"),
        ("7. Adaptive RAG", AdaptiveRAG, "送料はいくらですか？"),
        # AgenticRAGはWeb検索を行うため、実行環境によっては時間がかかったり
        # ネットワーク制限で失敗する場合がある点に注意。
        ("8. Agentic RAG", AgenticRAG, "海外発送ルールと国際配送の一般的な相場をまとめて"),
    ]

    for title, rag_class, q in demos:
        print(f"\n=== {title} ===")
        print(f"質問: {q}")
        try:
            print(f"回答: {rag_class().run(q)}")
        except Exception as e:  # デモ全体が1つのエラーで止まらないようにする
            print(f"実行中にエラーが発生しました: {e}")


if __name__ == "__main__":
    main()
