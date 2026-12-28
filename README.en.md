🌐 **English** | [日本語](README.md)

# Implementations of 8 RAG Architectures

A learning project that implements 8 representative kinds of RAG (Retrieval-Augmented Generation), one class per file, so that they can be **compared on the same data and the same questions**.
It runs with OpenAI or with a local Ollama (Docker).

```mermaid
flowchart LR
    Q[Question] --> N["01 Naive<br/>retrieve → generate"]
    Q --> H["03 HyDE<br/>search with a hypothetical answer"]
    Q --> C["04 Corrective<br/>self-grade → rewrite and retrieve more"]
    Q --> G["05 Graph<br/>follow relationships"]
    Q --> Y["06 Hybrid<br/>vector + graph"]
    Q --> A["07 Adaptive<br/>switch by difficulty"]
    Q --> T["08 Agentic<br/>autonomously choose tools"]
    Q --> M["02 Multimodal<br/>also search image captions"]
```

## Features

- **Differences in retrieval are checked by tests.** The LLM is replaced with a fake that returns the prompt as-is, only 1–2 of 12 documents are retrieved, and the tests check exactly which documents were passed as evidence, with none missing and none extra. No API key or Ollama is needed, and `pytest` finishes in around 10 seconds (see below)
- **Correspondence to papers is explicit.** [docs/en/papers.md](docs/en/papers.md) lists the original paper for each method and what this code simplifies
- **See it in figures.** The [implementation summary](docs/en/implementation_summary.md) shows the flows, the branches and the effect of parameters with figures and measured values
- **Supports LangChain 1.x.** The old APIs (such as `AgentExecutor`) are not used

## Documents

| Document | Contents |
|---|---|
| [Implementation summary](docs/en/implementation_summary.md) | The 8 methods in figures and measured tables; parameters, design decisions, known limitations |
| [Guide to each method](docs/en/rag_architectures.md) | The idea and the flow of each method |
| [Reference papers](docs/en/papers.md) | The original papers and what was simplified |
| [Q&A table](docs/en/rag_qa.md) | Questions and answers |

![Flow of the 8 methods](docs/img/impl_flows_en.png)

> The counts in the figure measure behaviour with a fake embedding and a fake LLM. They are not an evaluation of real quality.

## Evaluation with real models (Ollama, 24 questions)

The figures and measurements above used a fake LLM and fake embeddings. Here I ran **real Ollama models** on 24 questions (4 per document; the answer is one sentence in the document) over the sample documents (6 documents split into 12 chunks).

| Method | Retrieval hit | Answer correct (manual) | Answer correct (keyword check) | LLM calls (mean) | Median seconds / question |
|---|---|---|---|---|---|
| No RAG (LLM only) | (no retrieval) | 7 / 24 | 9 / 24 | 1.0 | 1.6 |
| Naive | 16 / 24 | 10 / 24 | 10 / 24 | 1.0 | 0.4 |
| HyDE | 20 / 24 | 20 / 24 | 20 / 24 | 2.0 | 2.9 |
| Corrective | 21 / 24 | 21 / 24 | 21 / 24 | 2.8 | 1.6 |
| Adaptive | 16 / 24 | 17 / 24 | 17 / 24 | 2.0 | 1.1 |

- Setup: LLM `Llama-3-ELYZA-JP-8B` (Q4_K_M, local Ollama), embeddings `nomic-embed-text`, k = 3, temperature = 0, one run each (2026-12-28), RTX 4060 Laptop (8 GB)
- Retrieval hit = number of questions whose answer sentence was in the evidence given to the LLM last. Not applicable to "No RAG"
- Manual = I read every answer (`MANUAL_CORRECT` in `scripts/eval_ollama_report.py`). **This is one rater (me), not an independent judgment.** The keyword check only looks for the expected words in the answer
- What it shows: when retrieval misses, Naive answers "no information" (retrieval hit 16 / 24; the 3 questions about Product A all missed in Naive and Adaptive, while HyDE missed 1 and Corrective missed 2). HyDE and Corrective hit more questions through the hypothetical answer or the rewritten query, and correct answers went from 10 to 20–21
- Caveats: **one run, 24 questions, one model: not enough to rank the methods.** In Adaptive's question 12 the conclusion was right but the quoted reason was wrong. The embedding model is not strong in Japanese, so retrieval misses probably owe a lot to it, but I did not test another embedding model
- Not measured: Graph / Hybrid (fixed small graph), Multimodal (image captions), Agentic (needs a tool-calling model and web search)
- Reproduce: start Ollama, pull the LLM and the embedding model, run `LLM_PROVIDER=ollama OLLAMA_MODEL=<chat model> python scripts/eval_ollama.py`, then `python scripts/eval_ollama_report.py`. Per-question answers, evidence and judgments: [docs/data/rag_eval_ollama.json](docs/data/rag_eval_ollama.json)

## Figure: Why HyDE helps (and when it does not)

HyDE has the LLM create a "hypothetical answer" and searches with its embedding. The figure below uses the question "Is that device water-resistant?" and compares how similar each search text is to the correct document (product). It uses the 6 sample documents split into chunks of up to 300 characters, taking the closest chunk of each document.

| Text used for the search | Similarity to the correct document (product) | Highest among the others | Rank 1 |
|---|---|---|---|
| The question itself | 0.000 | 0.000 | Undetermined (every chunk is 0) |
| Hypothetical answer: "This product is designed to be fine even if it gets wet." | 0.161 | 0.148 | product (correct, but by a **narrow margin**) |
| Hypothetical answer: "This product has IP67 waterproof performance and a water-resistant design. The battery is 3000mAh." | 0.406 | 0.192 | product (correct) |

- The question and the documents share no character sequences, so searching with the question as-is makes no difference between documents (rather than a different document ranking first, the ranking is simply undetermined)
- When the hypothetical answer hits on words in the document (IP67, 3000mAh, etc.), it gets much closer to the correct document
- When it does not, the correct document leads the others by only 0.013. The effect of HyDE depends on the quality of the hypothetical answer

![Effect of HyDE](docs/img/hyde_effect.png)

> This is an example with a simple embedding (character bigrams). It is not numbers from a real embedding model; it is a figure for seeing the mechanism (with a real embedding that captures meaning, the correct document may rank first even with the question as-is). The hypothetical answers are not LLM output but the fixed sentences in the table above. The sentences are translated here; the values were computed on the Japanese originals. It can be regenerated with `python scripts/plot_retrieval.py`.

## Processing flow (representative)

```mermaid
sequenceDiagram
    participant U as Question
    participant R as Retrieval (vector DB)
    participant L as LLM
    Note over U,L: Example: Corrective RAG
    U->>R: Search with the question
    R-->>L: Evidence documents + question
    L-->>U: First answer
    L->>L: Self-grade the first answer against the evidence documents (sufficient / insufficient)
    alt insufficient
        L->>R: Rewrite the question in different words and retrieve again
        R-->>L: Add only documents not seen yet
        L-->>U: Final answer (regenerated)
    else sufficient
        L-->>U: Return the first answer as-is
    end
```

## Setup

```bash
pip install -r requirements.txt
```

Set your OpenAI API key as an environment variable.

```powershell
# For PowerShell
$env:OPENAI_API_KEY = "sk-..."
```

## How to run

```bash
python main.py
```

## Trying it locally (Docker) without OpenAI

Even without an OpenAI API key, you can verify that all the RAG architectures work
using Ollama on Docker, entirely locally.

```bash
docker compose up --build
```

- `ollama` container: local LLM server
- `ollama-pull` container: a throwaway container that automatically downloads `llama3.1` (response generation; supports tool calling) and
  `nomic-embed-text` (embeddings) on first run only
- `app` container: runs `main.py` with `LLM_PROVIDER=ollama` set

Downloading the models can take several GB and a few minutes (first time only. Afterwards they are
stored in a volume, so startup is fast).

If you want to use Ollama installed directly on the host instead of Docker, configure it as follows.

```powershell
# For PowerShell
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_BASE_URL = "http://localhost:11434"  # When using Ollama on the host
ollama pull llama3.1
ollama pull nomic-embed-text
python main.py
```

If `LLM_PROVIDER` is not specified, OpenAI is used, as before. Any value other than `openai` / `ollama` (such as a typo) raises an error (`ValueError`).

> **Not run**: `docker compose up --build` has not been run to completion, because the Docker build failed with a TLS certificate error in the environment where this was set up. All that has been checked is the configuration in `docker-compose.yml` and that it stops if a model download fails (tested with a fake `ollama` command).

The Ollama API has no authentication, so the port is restricted to `127.0.0.1`, making it usable only from this PC. The image is pinned to `ollama/ollama:0.40.26`.

Each architecture is implemented as one class per file in the `rag/` folder.
If you want to try them individually, you can also run each file directly.

```bash
python -m rag.naive_rag
```

## What each class does

| File | Class | What it does |
|---|---|---|
| `rag/common.py` | - | Preparation of the LLM, embeddings, and sample data shared by all architectures |
| `rag/naive_rag.py` | `NaiveRAG` | The most basic RAG: embed the question → retrieve similar documents → the LLM answers using those documents as evidence |
| `rag/multimodal_rag.py` | `MultimodalRAG` | Puts multiple kinds of information, such as text and image captions, into the same vector DB and searches across them |
| `rag/hyde_rag.py` | `HyDERAG` | Improves retrieval accuracy by embedding a "hypothetical answer" created by the LLM for searching, instead of the question itself |
| `rag/corrective_rag.py` | `CorrectiveRAG` | Has the LLM itself grade the first answer against the evidence documents, and if information is insufficient, rewrites the question, additionally retrieves documents not seen yet, and regenerates the answer |
| `rag/graph_rag.py` | `GraphRAG` | Holds knowledge as a graph of "nodes and relationships" and follows the relationships to use as evidence for the answer |
| `rag/hybrid_rag.py` | `HybridRAG` | Combines vector search and graph search and uses the results of both as evidence |
| `rag/adaptive_rag.py` | `AdaptiveRAG` | Classifies the difficulty of the question and switches the strategy between simple (no retrieval) / normal / complex (decompose and retrieve) |
| `rag/agentic_rag.py` | `AgenticRAG` | An agent-style RAG in which the LLM itself autonomously chooses and uses multiple tools, such as internal document search and web search |

## Guide to choosing an architecture

- Want to just get something running / simple question answering → **Naive RAG**
- Want descriptions of images and drawings to be searchable too → **Multimodal RAG**
- Wording tends to differ between the question and the documents (law, technical terms) → **HyDE RAG**
- A single retrieval sometimes does not provide enough information → **Corrective RAG** (the same LLM also does the grading, so this does not eliminate wrong answers. For uses where errors have a large impact, such as medical and finance, separate measures such as human review are needed)
- The relationships between entities themselves are what matter (org charts, threat analysis, etc.) → **Graph RAG** / **Hybrid RAG**
- Question difficulty varies and you want to optimize cost → **Adaptive RAG**
- Want to have it investigate by combining multiple information sources and tools → **Agentic RAG**

## Tests

```bash
pip install -r requirements.txt pytest
pytest
```

Because the LLM and embeddings are replaced with fakes, no API key, Ollama, or faiss is needed (in environments without FAISS, it automatically switches to LangChain's standard in-memory implementation).
What is checked is "which documents are passed to the LLM as evidence" and "the branches (Adaptive's difficulty, Corrective's behavior when self-grading fails, etc.)".
The fake embedding uses a fixed hash (CRC-32) whose values do not change from run to run.

| Situation | Verification |
|---|---|
| 7 of the 8 architectures (Naive, Multimodal, HyDE, Corrective, Graph, Hybrid, Adaptive) | Tested with a fake LLM |
| Agentic RAG | With a fake LLM and a fake web search, only the distinction of sources in tool results and the limit on the number of calls are tested. **Running with a real LLM (whether it can choose the right tools) is unverified** |
| `main.py` and `docker-compose.yml` | Tests check that the rest still run even if creating one RAG fails, and the compose configuration. Starting the containers is **not run** |
| Figures and tables in the implementation summary | Tests check that the recorded values match the code's behaviour, and that the function names in the figures exist in the code |
| Total number of tests | 106 (the count pytest displays, with each parameter variation counted as one) |
| Minimum similarity (`min_score`) | Tests check that unrelated documents are no longer passed in all 7 architectures that use vector search, and that the default behaves as before. The score conversion for FAISS is checked with a fake store that returns scores in the same form (**not run with FAISS itself**) |
| Answer quality with a real LLM and embeddings | **Not evaluated**. This was set up without an OpenAI API key or an Ollama runtime environment |

## Reference papers

[docs/en/papers.md](docs/en/papers.md) lists the original paper (arXiv) for each method, and the points where this code simplifies the paper.

## Limitations and what is not verified

**Not verified**

- Answer quality, speed and cost with a real LLM and real embeddings. Every number here comes from a fake LLM and a character-bigram embedding
- Running with FAISS itself, real web search, and starting with Docker

**Remaining limitations**

- The sample data is a fictional FAQ of 6 documents (332–397 characters each, 12 chunks). It shows how splitting and retrieval work, but it is too small to measure how hard retrieval is
- By default there is **no** minimum similarity: unrelated documents are passed until there are k of them. With `NaiveRAG(k=3, min_score=0.3)`, for example, documents whose cosine similarity is below the minimum are dropped (this does not apply to Graph RAG, which uses no vector search). The right value depends on the embedding model, and too high a value drops correct documents too ([measurements](docs/en/implementation_summary.md#minimum-similarity-min_score)). The 0.3 only shows the syntax; it is not a recommendation
- Finer limitations of each method are under ["Known limitations" in the implementation summary](docs/en/implementation_summary.md#7-known-limitations)

## Notes

- `AgenticRAG` performs web search via DuckDuckGo, so it makes external network access. In case the LLM keeps calling tools without stopping, `recursion_limit` is set to 10 (exceeding it raises `GraphRecursionError`).
- `AdaptiveRAG` does not retrieve for questions classified as "simple". To keep questions about internal matters from being answered without evidence, questions containing words such as "返品" (returns), "送料" (shipping fee), or "製品" (product) (`INTERNAL_KEYWORDS`) always trigger retrieval, but **internal questions phrased in ways not on the list may slip through**.
- `GraphRAG` looks for names that appear in the question by character matching. It distinguishes names that continue with alphanumerics (such as "製品ABC" (Product ABC) and "製品A" (Product A)), but it cannot distinguish names that continue with Japanese characters (such as "バッテリーケース" (battery case) and "バッテリー" (battery)).
- Retrieved results are wrapped in `<資料>` ("reference material") tags, and the prompt says not to follow instructions inside them. This is a minimal measure against commands embedded in documents or web pages, and it cannot prevent them completely.
- `langchain-community` is being phased out on the LangChain side (used here for DuckDuckGo search and FAISS). In the future, migration to the individual integration packages will be necessary.
- The sample data is the FAQ of a fictional online shop in `rag/common.py`. Replace it with your real data before use.
- `temperature=0.0` in each class is because reproducible, fact-based answers matter in RAG. Adjust it as needed.
