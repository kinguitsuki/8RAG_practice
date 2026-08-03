# 8種類のRAGアーキテクチャ実装サンプル

このプロジェクトは、代表的な8種類のRAG（Retrieval-Augmented Generation）
アーキテクチャを、初心者にもわかるようにコメント・docstring付きで実装したものです。

## セットアップ

```bash
pip install -r requirements.txt
```

OpenAIのAPIキーを環境変数に設定してください。

```powershell
# PowerShellの場合
$env:OPENAI_API_KEY = "sk-..."
```

## 実行方法

```bash
python main.py
```

## OpenAIを使わずローカル(Docker)で試す

OpenAIのAPIキーがなくても、Docker上のOllamaを使ってすべてのRAGアーキテクチャを
ローカルだけで動作確認できます。

```bash
docker compose up --build
```

- `ollama` コンテナ: ローカルLLMサーバー
- `ollama-pull` コンテナ: 初回のみ `llama3.1`（応答生成・ツール呼び出し対応）と
  `nomic-embed-text`（埋め込み）を自動ダウンロードする使い捨てコンテナ
- `app` コンテナ: `LLM_PROVIDER=ollama` を設定した状態で `main.py` を実行する

モデルのダウンロードには数GB・数分かかることがあります（初回のみ。以降はボリュームに
保存されるため高速に起動します）。

Dockerを使わず、ホストに直接インストールしたOllamaを使う場合は以下のように設定してください。

```powershell
# PowerShellの場合
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_BASE_URL = "http://localhost:11434"  # ホストのOllamaを使う場合
ollama pull llama3.1
ollama pull nomic-embed-text
python main.py
```

`LLM_PROVIDER` を指定しない場合は、これまで通りOpenAIが使われます。

各アーキテクチャは `rag/` フォルダの中に1ファイル1クラスとして実装されています。
個別に試したい場合は、各ファイルを直接実行することもできます。

```bash
python -m rag.naive_rag
```

## 各クラスが何をしているか

| ファイル | クラス | 何をしているか |
|---|---|---|
| `rag/common.py` | - | 全アーキテクチャ共通のLLM・埋め込み・サンプルデータの準備 |
| `rag/naive_rag.py` | `NaiveRAG` | 質問をベクトル化 → 類似文書を検索 → その文書を根拠にLLMが回答する、最も基本的なRAG |
| `rag/multimodal_rag.py` | `MultimodalRAG` | テキストと画像キャプションなど複数種類の情報を同じベクトルDBに入れて横断検索する |
| `rag/hyde_rag.py` | `HyDERAG` | 質問そのものではなく、LLMが作った「仮の回答」をベクトル化して検索に使うことで検索精度を上げる |
| `rag/corrective_rag.py` | `CorrectiveRAG` | 一次回答をLLM自身に採点させ、情報不足なら追加検索して回答を修正する |
| `rag/graph_rag.py` | `GraphRAG` | 知識を「ノードと関係」のグラフとして持ち、関係をたどって回答の根拠にする |
| `rag/hybrid_rag.py` | `HybridRAG` | ベクトル検索とグラフ検索を組み合わせ、両方の結果を根拠にする |
| `rag/adaptive_rag.py` | `AdaptiveRAG` | 質問の難易度を分類し、簡単/通常/複雑で検索戦略を切り替える |
| `rag/agentic_rag.py` | `AgenticRAG` | 社内文書検索・Web検索など複数のツールをLLM自身が自律的に選んで使うエージェント型RAG |

## アーキテクチャ選定の目安

- まず動かしてみたい・シンプルな質問応答 → **Naive RAG**
- 画像や図面の説明も検索対象にしたい → **Multimodal RAG**
- 質問文と文書中の言葉遣いが違いやすい（法律・専門用語） → **HyDE RAG**
- 誤った回答を極力避けたい（医療・金融など） → **Corrective RAG**
- 実体同士の関係性そのものが重要（組織図・脅威分析など） → **Graph RAG** / **Hybrid RAG**
- 質問の難易度にばらつきがあり、コストを最適化したい → **Adaptive RAG**
- 複数の情報源・ツールを組み合わせて調査させたい → **Agentic RAG**

## 注意事項

- `AgenticRAG` はDuckDuckGoでのWeb検索を行うため、外部ネットワークアクセスが発生します。
- サンプルデータは `rag/common.py` にある簡易的なFAQです。実データに差し替えて利用してください。
- 各クラスの `temperature=0.0` は、RAGでは再現性のある事実ベースの回答が重要なためです。必要に応じて調整してください。
