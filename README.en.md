# Eight RAG architectures, side by side

> Japanese documentation is primary: [README.md](README.md). This page is an English summary.

Eight Retrieval-Augmented Generation designs, one class per file, runnable on the **same data and the same questions** with either OpenAI or a local Ollama (Docker).

```mermaid
flowchart LR
    Q[Question] --> N["01 Naive<br/>retrieve → generate"]
    Q --> M["02 Multimodal<br/>image captions indexed too"]
    Q --> H["03 HyDE<br/>search with a hypothetical answer"]
    Q --> C["04 Corrective<br/>self-grade → retrieve again"]
    Q --> G["05 Graph<br/>follow relations"]
    Q --> Y["06 Hybrid<br/>vector + graph"]
    Q --> A["07 Adaptive<br/>route by difficulty"]
    Q --> T["08 Agentic<br/>LLM picks tools"]
```

## What is in here

- **Retrieval differences are tested, not assumed.** The LLM is replaced by an echo that returns its prompt, so tests check *which documents were passed as evidence* — no API key, Ollama, or faiss needed (falls back to LangChain's in-memory vector store).
- **Papers mapped to code**, including what the code simplifies: [docs/papers.md](docs/papers.md) (RAG 2005.11401, HyDE 2212.10496, CRAG 2401.15884, Adaptive-RAG 2403.14403, GraphRAG 2404.16130, HybridRAG 2408.04948, ReAct 2210.03629, Self-RAG 2310.11511, RAG survey 2312.10997).
- **Ported to LangChain 1.x**: all nine modules failed to import on the current release before; the agent now uses `langchain.agents.create_agent` and prints its tool-call trace.

### Why HyDE helps (figure)

When the query shares few words with the document (e.g. "is that device waterproof?" vs "IP67 water resistance"), retrieving with the raw query ranks the wrong document first.
HyDE asks an LLM for a *hypothetical answer* and retrieves with that.

![HyDE effect](docs/img/hyde_effect.png)

> Illustration with a toy character-bigram embedding and a fixed hypothetical answer — not numbers from a real embedding model. Regenerate with `python scripts/plot_retrieval.py`.

## Verification status

| Item | Status |
|---|---|
| 7 of 8 architectures (Naive, Multimodal, HyDE, Corrective, Graph, Hybrid, Adaptive) | Tested with a fake LLM (10 tests) |
| Agentic RAG | **Not tested** (needs a tool-calling fake LLM); import checked only |
| Answer quality with a real LLM / real embeddings | **Not evaluated** (no OpenAI key or Ollama runtime was available) |
| Docker build | Not verified on the machine used for this pass (TLS-inspection certificate error during `pip install`; not bypassed) |

## Run

```bash
pip install -r requirements.txt && python main.py          # OpenAI (set OPENAI_API_KEY)
docker compose up --build                                    # fully local with Ollama
pytest                                                       # no keys needed
```
