🌐 [English](en/papers.md) | **日本語**

# 参考論文

各アーキテクチャの元になった論文です。タイトル・著者・投稿年月は、arXiv の abstract ページで確認しました(2026-12-25)。
**実装は論文の完全な再現ではありません**。考え方を小さなコードで体験するための簡易版で、論文の評価結果を再現したものではありません。

| # | アーキテクチャ | 論文 | arXiv | 投稿 | このリポジトリとの関係 |
|---|---|---|---|---|---|
| 01 | Naive RAG(基本形) | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | [2005.11401](https://arxiv.org/abs/2005.11401) | 2020-05 | 「検索して根拠を渡し、生成する」基本形のみ。論文のモデル(DPR + BART)は使っていない |
| 03 | HyDE | Gao et al., *Precise Zero-Shot Dense Retrieval without Relevance Labels* | [2212.10496](https://arxiv.org/abs/2212.10496) | 2022-12 | 仮回答の埋め込みで検索する核の部分(HyDE は論文中の手法名) |
| 04 | Corrective RAG | Yan et al., *Corrective Retrieval Augmented Generation* | [2401.15884](https://arxiv.org/abs/2401.15884) | 2024-01 | 論文の「検索の評価器 + 補正」を、LLM の自己採点 + 質問を書き換えた追加検索に簡略化。論文の軽量評価器や Web 検索による補正は含まない |
| 05 | Graph RAG | Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* | [2404.16130](https://arxiv.org/abs/2404.16130) | 2024-04 | 「関係をたどる」発想のみ。論文のコミュニティ検出・要約は含まない(手書きの小さなグラフ) |
| 06 | Hybrid RAG | Sarmah et al., *HybridRAG: Integrating Knowledge Graphs and Vector Retrieval Augmented Generation for Efficient Information Extraction* | [2408.04948](https://arxiv.org/abs/2408.04948) | 2024-08 | ベクトル検索とグラフ検索の両方を根拠にする点のみ |
| 07 | Adaptive RAG | Jeong et al., *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity* | [2403.14403](https://arxiv.org/abs/2403.14403) | 2024-03 | 質問の難易度で戦略を切り替える点。論文は分類器を学習するが、ここでは LLM に分類させる |
| 08 | Agentic RAG | Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* | [2210.03629](https://arxiv.org/abs/2210.03629) | 2022-10 | 「考える → ツールを呼ぶ → 結果を見る」のループの元。実装は LangChain の `create_agent` |

関連して読むとよいもの:

| 論文 | arXiv | 内容 |
|---|---|---|
| Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* | [2310.11511](https://arxiv.org/abs/2310.11511) | 検索の要否と回答の質を、モデル自身が判断しながら生成する。Corrective RAG と問題意識が近い |
| Gao et al., *Retrieval-Augmented Generation for Large Language Models: A Survey* | [2312.10997](https://arxiv.org/abs/2312.10997) | Naive / Advanced / Modular RAG の整理。全体像の把握に |

02 Multimodal RAG は、特定の論文に対応させていません(画像のキャプションをテキストとして扱う簡易版のため)。
