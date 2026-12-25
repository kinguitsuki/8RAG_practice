🌐 [English](en/rag_qa.md) | **日本語**

# RAG QA表

`rag/` 以下の各アーキテクチャに関する質疑応答をまとめたQA表です。
実装や設計判断で疑問が出た際に、ここへ追記していきます。

| No. | 質問 | 回答（要約） | 関連ドキュメント/実装 |
|---|---|---|---|
| 1 | RAGって最初からDBにRAGで検索で引っかかりやすいように登録しておけばNaive RAGで問題ないですか？ | データ登録側の工夫（チャンク分割・メタデータ付与・表現の平易化）は検索精度向上に有効だが、それだけでは解決できない問題が残る。①質問と文書の語彙が乖離している場合（→HyDE RAG）、②検索結果自体が不十分/誤っている可能性がある場合（→Corrective RAG）、③実体同士の関係性を問う質問の場合（→Graph RAG/Hybrid RAG）、④質問の難易度に幅がある場合（→Adaptive RAG）、⑤社内DB以外の情報源が必要な場合（→Agentic RAG）は、Naive RAGでは対応できない。質問と回答が1対1で対応するシンプルなFAQ用途であれば、事前登録の工夫だけでNaive RAGで十分。 | [rag/naive_rag.py](../rag/naive_rag.py)<br>[docs/rag_architectures.md](rag_architectures.md) |

## 補足: 判断の軸

QAを追加する際は、以下の観点で「なぜNaive RAGでは足りないか／足りるか」を整理すると分類しやすい。

- 質問文の語彙 vs 文書の語彙が一致しているか（→HyDE）
- 誤答のリスク許容度（→Corrective）
- 「関係性」を問う質問かどうか（→Graph/Hybrid）
- 質問難易度の分散があるか（→Adaptive）
- 社内DB以外の情報源が必要か（→Agentic）
