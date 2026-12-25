🌐 **English** | [日本語](../rag_architectures.md)

# Reference Guide to the 8 RAG Architectures

A one-by-one summary of what each architecture does, based on the implementation code under `rag/`.
For figures and measured values, see the [implementation summary](implementation_summary.md).

---

## 01. Naive RAG

**Implementation**: `rag/naive_rag.py` — `NaiveRAG`
**Suited for**: Simple cases where each question maps one-to-one to an answer, such as an internal FAQ bot

The minimal RAG setup: embed the question, retrieve highly similar documents from the vector DB, and have the LLM answer based on those documents. It is the foundation for all the other architectures.

**Flow**
1. Split documents into chunks and register them in the vector DB (FAISS)
2. Embed the question and retrieve similar documents (k=3)
3. Embed the retrieved results into the prompt and have the LLM answer

```text
Question → embed → FAISS search k=3 → LLM answer
```

- **Design point**: When the context does not contain the answer, the LLM is made to say explicitly that there is no information, which prevents wrong answers caused by hallucination.
- **In a nutshell**: The minimal RAG setup — "retrieve first, then hand it to the LLM".

| Vector Store | Best for |
|---|---|
| FAISS (in-memory) | FAQ / simple Q&A |

---

## 02. Multimodal RAG

**Implementation**: `rag/multimodal_rag.py` — `MultimodalRAG`
**Suited for**: Troubleshooting in manufacturing (searching across photo descriptions + manuals + FAQs)

Integrates multiple kinds of information — not only text but also image descriptions (captions) — into the same vector space and searches across them regardless of modality. Instead of image embeddings such as CLIP, this implementation treats text describing the image as additional data, so the idea can be experienced simply.

**Flow**
1. Register text documents + image caption documents together in the vector DB (FAISS; an in-memory implementation if FAISS is unavailable; previously Chroma)
2. For a question, retrieve highly relevant information regardless of modality (k=4)
3. Have the LLM answer using the retrieved results as context

```text
Text documents + image captions
        ↓ into the same vector DB
Question → cross-modal vector search k=4 → LLM answer
```

- **Design point**: By treating "text evidence" and "image evidence" as a single collection without distinguishing them, the retrieval logic stays simple.
- **The real thing**: In production, it is common to embed the images themselves with CLIP or similar and place them in the same space as the text.

| Vector Store | Best for |
|---|---|
| Vector DB | Cross-search over images + documents |

---

## 03. HyDE RAG (Hypothetical Document Embeddings)

**Implementation**: `rag/hyde_rag.py` — `HyDERAG`
**Suited for**: Cases such as contract search, where the wording of the question tends to differ from the wording in the documents

When a question is short or vague, embedding it as-is may not give a vector close to the information you want. HyDE first has the LLM generate a plausible "hypothetical answer", then embeds that hypothetical answer and uses it for retrieval, which improves retrieval accuracy.

**Flow**
1. Pass the question to the LLM and have it generate a hypothetical answer (the HyDE document)
2. Embed the hypothetical answer and search for documents with that vector (k=3)
3. Have the LLM generate the final answer using the retrieved results as context

```text
Question → LLM: generate a hypothetical answer
Hypothetical answer → embedding → FAISS search k=3 → LLM answer
```

- **Design point**: The hypothetical answer is generated "concisely, even if the facts are somewhat inaccurate". If it is too long, the vector becomes blurred and retrieval accuracy actually drops.
- **Core idea**: Unlike Naive RAG, it looks for documents close to the "phrasing and vocabulary" of the hypothetical answer, not of the question itself.

| Vector Store | Best for |
|---|---|
| FAISS | Specialized document search where vocabulary tends to diverge |

---

## 04. Corrective RAG (CRAG)

**Implementation**: `rag/corrective_rag.py` — `CorrectiveRAG`
**Suited for**: Cases such as an internal FAQ, where a single retrieval sometimes does not provide enough information (the same LLM also does the grading, so this does not eliminate wrong answers. For uses where errors have a large impact, such as medical and finance, separate measures such as human review are needed)

Ordinary RAG ends once it has retrieved. Corrective RAG has the LLM itself grade the generated answer, and if it judges the information to be insufficient, it performs additional retrieval and corrects the answer. The aim is "not returning an insufficient answer as-is".

**Flow**
1. Retrieve as usual and generate a first answer
2. Have the LLM itself evaluate the validity and sufficiency of the first answer against the retrieved documents (a binary: sufficient / insufficient)
3. Only when judged "insufficient", have the LLM rewrite the question in different words, and additionally retrieve only documents not seen yet
4. Regenerate the final answer including the additional information

```text
Question → vector search k=3 → first answer → self-grading
                                    │
                         if verdict = insufficient
                                    ↓
        rewrite question → additional search (excluding documents already seen) → regenerate final answer
```

- **Design point**: The self-grading output is restricted to a binary "sufficient" / "insufficient", which keeps the downstream code branch stable. Free-form output tends to make the branch unstable. If there is not a single new document, it does not regenerate, and returns the first answer with a note saying so.

| Vector Store | Best for |
|---|---|
| Vector DB | Questions where a single retrieval sometimes does not provide enough information |

---

## 05. Graph RAG

**Implementation**: `rag/graph_rag.py` — `GraphRAG`
**Suited for**: Domains where "relationships" are the main subject, such as threat intelligence analysis, org charts, and product composition

Represents information as a graph of "nodes (entities)" and "edges (relationships)", and follows the relationships relevant to the question to use as evidence for the answer. Whereas vector search looks for things by "closeness in meaning", Graph RAG can explicitly handle "connections between entities".

**Flow**
1. Build the graph in advance in the form (entity A) -[relation]→ (entity B)
2. Starting from the entities that appear in the question, follow the relevant edges to collect facts
3. Have the LLM answer using the collected facts (triples) as context

```text
Product A ─IP67 waterproof→ Water resistance
Product A ─3000mAh→ Battery
Product A ─domestic shipping 500 yen→ Delivery method
```

- **Design point**: This implementation determines entities in a simple way, by checking whether a node name appears as a word in the question text ("Product ABC" does not match "Product A"; if the same relationship is found twice, it is merged into one). In production, NER (named entity recognition) or LLM-based extraction is preferable.

| Store | Best for |
|---|---|
| networkx.MultiDiGraph | Domains where relationships between entities are essential |

---

## 06. Hybrid RAG

**Implementation**: `rag/hybrid_rag.py` — `HybridRAG`
**Suited for**: Cases that handle both unstructured and structured data, such as new drug research (similarity search over papers + exploring relationships between compounds)

Combines vector search (semantic similarity) and graph search (relationships between entities). Vector search supplies "similar passages" and graph search supplies "structured facts"; they complement each other, so together they cover information that either one alone could not fully capture.

**Flow**
1. Retrieve relevant documents for the question with vector search
2. Retrieve relationship information for the same question with graph search (reusing GraphRAG)
3. Combine both results into a single context and have the LLM answer

```text
Question
 ├→ FAISS vector search k=3      (similar passages)
 └→ graph search (reuses GraphRAG) (structured facts)
        ↓ both into one prompt
      LLM answer
```

- **Design point**: The graph search part reuses the GraphRAG class as-is, showing that architectures can be combined as components.

| Vector | Graph | Best for |
|---|---|---|
| FAISS | networkx | Using unstructured + structured data together |

---

## 07. Adaptive RAG

**Implementation**: `rag/adaptive_rag.py` — `AdaptiveRAG`
**Suited for**: Cases such as customer support for an e-commerce site, which handles a wide range from simple to complex questions

Applying the same processing (the same cost) to every question is inefficient. Adaptive RAG first has the LLM classify the difficulty and type of the question, and switches the retrieval strategy accordingly (no retrieval / normal retrieval / decompose and retrieve multiple times).

**Flow**
1. Have the LLM classify the question's difficulty (simple / normal / complex)
2. Branch the processing according to the classification result
3. Generate the answer with the corresponding strategy

```text
Question → LLM classifies difficulty
  ├─ simple  → answer immediately without retrieval   (greetings and general knowledge only; lowest cost)
  ├─ normal  → retrieve once → answer                 (equivalent to Naive RAG)
  └─ complex → split question into 2–3 → retrieve for each → integrate and answer
```

- **Design point**: Notation variants such as "複雑。" ("complex" with a trailing period) are absorbed. If the result is still an unexpected string, or if decomposing the question yields nothing, it falls back to normal RAG as the safe side.
- **Limitation**: Questions classified as "simple" are not retrieved for. To keep questions about internal matters from being answered without evidence, questions containing keywords such as "返品" (returns) or "送料" (shipping fee) always trigger retrieval, but questions phrased in ways not on the list may slip through.

| Vector Store | Best for |
|---|---|
| FAISS | Situations where question difficulty varies and you want to optimize cost |

---

## 08. Agentic RAG

**Implementation**: `rag/agentic_rag.py` — `AgenticRAG`
**Suited for**: Tasks that a single retrieval method cannot complete, such as market research (combining the internal DB + web search and compiling the findings)

Makes the LLM itself behave as an "agent" that autonomously chooses and runs whichever tools it needs from several, such as "internal document search" and "web search". Unlike simple RAG, the LLM plans and executes multiple tool calls on its own for a single question.

**Flow**
1. Define tools such as "internal document search" and "web search"
2. Pass the tool list and the question to the LLM and run it as an agent
3. The agent calls tools as needed and compiles the final answer

```text
Agent (Tool Calling)
  ├─ search_internal_docs   (FAISS search; for internal policies)
  └─ web_search             (web search via DuckDuckGo; for latest information; *external network access*)
        ↓
      Final answer
```

- **Design point**: Because each tool's docstring is what the LLM uses to decide which tool to pick, it is important to state clearly what each tool is for. Tool results are wrapped with their source (internal documents / web search), and the LLM is told not to follow instructions inside them. In case it keeps calling tools without stopping, `recursion_limit` is set to 10.

| Retriever | Web | Best for |
|---|---|---|
| FAISS | DuckDuckGo | Autonomous research across multiple information sources |
