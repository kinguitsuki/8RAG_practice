# 8種類のRAGアーキテクチャ実装

> English summary: [README.en.md](README.en.md)

代表的な 8 種類の RAG(Retrieval-Augmented Generation)を、**同じデータ・同じ質問で比べられる**ように、
1 ファイル 1 クラスで実装した学習用プロジェクトです。OpenAI でも、ローカルの Ollama(Docker)でも動きます。

```mermaid
flowchart LR
    Q[質問] --> N["01 Naive<br/>検索→生成"]
    Q --> H["03 HyDE<br/>仮回答で検索"]
    Q --> C["04 Corrective<br/>自己採点→追加検索"]
    Q --> G["05 Graph<br/>関係をたどる"]
    Q --> Y["06 Hybrid<br/>ベクトル+グラフ"]
    Q --> A["07 Adaptive<br/>難易度で切替"]
    Q --> T["08 Agentic<br/>ツールを自律選択"]
    Q --> M["02 Multimodal<br/>画像キャプションも検索"]
```

## 特徴

- **検索の違いをテストで確かめている。** LLM を「プロンプトをそのまま返す偽物」に差し替えて、どの文書が根拠として渡ったかを検査します。API キーも Ollama も不要で、`pytest` が数秒で終わります(後述)
- **論文との対応を明示。** 各手法の元論文と、このコードが何を簡略化しているかを [docs/papers.md](docs/papers.md) に書きました
- **図で見る。** 検索の違いを [docs/img/](docs/img/) と下の図で示します
- **LangChain 1.x に対応。** 旧 API(`AgentExecutor` など)は使っていません

## 図: HyDE が効く理由

質問が短く、文書と語が重ならないとき(例: 「あの端末は水に強い？」と「IP67の防水性能」)、質問をそのまま検索すると別の文書が上位になります。
HyDE は LLM に「仮の回答」を作らせ、その埋め込みで検索します。

![HyDE の効果](docs/img/hyde_effect.png)

> 簡易な埋め込み(文字 2 文字組)での例です。本物の埋め込みモデルの数値ではなく、仕組みを見るための図です。仮回答は固定の文を使っています。`python scripts/plot_retrieval.py` で再生成できます。

## 処理の流れ(代表)

```mermaid
sequenceDiagram
    participant U as 質問
    participant R as 検索(ベクトルDB)
    participant L as LLM
    Note over U,L: Corrective RAG の例
    U->>R: 質問で検索
    R-->>L: 根拠の文書 + 質問
    L-->>U: 一次回答
    L->>L: 一次回答を自己採点(十分/不足)
    alt 不足
        U->>R: 質問に「詳細」を足して追加検索
        R-->>L: 追加の根拠
        L-->>U: 最終回答(再生成)
    else 十分
        L-->>U: 一次回答をそのまま返す
    end
```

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

## テスト

```bash
pip install -r requirements.txt pytest
pytest
```

LLM と埋め込みを偽物に差し替えるので、API キー・Ollama・faiss は要りません(FAISS が無い環境では、LangChain 標準のインメモリ実装に自動で切り替わります)。
確かめているのは「どの文書が根拠として LLM に渡るか」と「分岐(Adaptive の難易度、Corrective の自己採点の失敗時など)」です。

| 状況 | 確認 |
|---|---|
| 8 種類のうち 7 種類(Naive・Multimodal・HyDE・Corrective・Graph・Hybrid・Adaptive) | 偽 LLM でのテストあり(10 件) |
| Agentic RAG | **テスト無し**(ツール呼び出し対応の偽 LLM が要るため)。import の確認のみ |
| 本物の LLM・埋め込みでの回答品質 | **未評価**。OpenAI の API キーも Ollama の実行環境も無い状態で整備したため |

## 参考論文

[docs/papers.md](docs/papers.md) に、各手法の元論文(arXiv)と、このコードが論文から簡略化している点を一覧にしています。

## 注意事項

- `AgenticRAG` はDuckDuckGoでのWeb検索を行うため、外部ネットワークアクセスが発生します。
- `langchain-community` は LangChain 側で段階的に廃止予定です(DuckDuckGo 検索・FAISS で使用)。将来は個別の統合パッケージへの移行が必要になります。
- サンプルデータは `rag/common.py` にある簡易的なFAQです。実データに差し替えて利用してください。
- 各クラスの `temperature=0.0` は、RAGでは再現性のある事実ベースの回答が重要なためです。必要に応じて調整してください。
