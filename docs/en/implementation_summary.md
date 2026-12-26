🌐 **English** | [日本語](../implementation_summary.md)

# Implementation Summary

How the 8 kinds of RAG behave, shown with figures and with values measured by actually running the code.

> **How to read the numbers here**
> The LLM is a fake that returns fixed sentences, and the embedding is a fake that only counts character bigrams. The values are the same on every run.
> They show **behaviour**: how many calls are made, which documents are passed, and where the flow branches.
> **They do not evaluate answer or retrieval quality.** Nothing here was measured with a real LLM or a real embedding model.

## 1. Overview

![Flow of the 8 methods](../img/impl_flows_en.png)

Every method follows the same skeleton: gather evidence → wrap it with `wrap_context` → pass it to the LLM. What differs is how the evidence is gathered.

### Modules

| File | Contents | Built on |
|---|---|---|
| `rag/common.py` | LLM / embedding switch, sample documents, chunking, vector store, evidence wrapping | `get_llm` `get_embeddings` `get_sample_chunks` `build_vectorstore` `wrap_context` |
| `rag/naive_rag.py` | `NaiveRAG` | `common` |
| `rag/multimodal_rag.py` | `MultimodalRAG` | `common` + one image caption |
| `rag/hyde_rag.py` | `HyDERAG` | `common` |
| `rag/corrective_rag.py` | `CorrectiveRAG`, and `AnswerGrade` for the grade | `common` |
| `rag/graph_rag.py` | `GraphRAG` | Only the LLM and wrapping from `common` (no embeddings), networkx |
| `rag/hybrid_rag.py` | `HybridRAG` | `common` + `GraphRAG.search_facts` |
| `rag/adaptive_rag.py` | `AdaptiveRAG` | `common` |
| `rag/agentic_rag.py` | `AgenticRAG` | `common` + LangChain's `create_agent`, DuckDuckGo search |
| `main.py` | Runs all 8 in order; if one fails, it moves on to the next | All classes |

### Inputs, outputs and main functions

The entry point is always `run(question: str) -> str` (`AgenticRAG` also takes `verbose`, which prints the tool calls).

| Method | What it searches with | Evidence passed to the LLM | Main functions |
|---|---|---|---|
| 1. Naive | The question | k documents | `run` |
| 2. Multimodal | The question | k items from documents and image captions | `run` |
| 3. HyDE | A hypothetical answer written by the LLM | k documents | `run` (`search_by_vector`) |
| 4. Corrective | The question, then a rewritten question if needed | k documents, up to 2k after the extra search | `run` `_search_more` |
| 5. Graph | Names that appear in the question | Relations such as "製品A-3000mAh->バッテリー" (product A – 3000mAh → battery) | `search_facts` `_retrieve_facts` `_mentions` |
| 6. Hybrid | The question + names in it | k documents + relations | `run` |
| 7. Adaptive | The question, or smaller questions split from it | None / k / k per smaller question (duplicates removed) | `_classify` `_parse_level` `_normal_rag` `_complex_rag` |
| 8. Agentic | Search text chosen by the LLM | Results of the tools it called | `search_internal_docs` `web_search` |

## 2. The 3 methods that branch

![State transitions of the 3 branching methods](../img/impl_branches_en.png)

- **Corrective**: if grading fails (an exception or an unexpected value), the answer is treated as lacking and the extra search runs. If there are no new documents, it does not regenerate; it returns the first answer with a note
- **Adaptive**: even if the LLM says "easy", a question containing an internal keyword (such as "送料", shipping fee) is always searched. A label that cannot be read becomes "normal"
- **Agentic**: the LLM decides when to finish. If it never does, `RECURSION_LIMIT` raises an exception

## 3. Measured: the same question for every method

Conditions: the 12 test documents, each class's default k, and the question from `main.py`, "海外発送の条件と製品Aの仕様を教えて" (tell me the overseas shipping terms and the specs of product A).
Only "easy" uses "こんにちは" (hello), because the question above contains internal keywords and never takes the "easy" path.

![LLM calls and searches per method](../img/impl_calls_en.png)

| Scenario | LLM | Search | Total steps | What it is |
|---|---|---|---|---|
| `naive` | 1 | 1 | 2 | |
| `multimodal` | 1 | 1 | 2 | |
| `hyde` | 2 | 1 | 3 | |
| `corrective_ok` | 2 | 1 | 3 | Graded sufficient |
| `corrective_ng` | 4 | 2 | 6 | Graded lacking |
| `corrective_error` | 4 | 2 | 6 | Grading raised an exception |
| `corrective_no_new` | 3 | 2 | 5 | Lacking, but no new documents exist (k=12) |
| `graph` | 1 | 1 | 2 | |
| `hybrid` | 1 | 2 | 3 | |
| `adaptive_easy` | 2 | 0 | 2 | Classified as easy |
| `adaptive_guard` | 2 | 1 | 3 | Classified as easy, but has an internal keyword |
| `adaptive_normal` | 2 | 1 | 3 | Classified as normal |
| `adaptive_complex` | 3 | 2 | 5 | Classified as complex, split into two |
| `adaptive_no_split` | 3 | 1 | 4 | Complex, but the split came back empty |
| `agentic_none` | 1 | 0 | 1 | Uses no tool |
| `agentic_one` | 2 | 1 | 3 | One internal search |
| `agentic_two` | 3 | 2 | 5 | Internal search + web search (fake) |

"Total steps" is LLM calls plus searches. Grading, classifying, splitting and rewriting also count as LLM calls.

What this shows:

- Corrective needs one more LLM call than Naive for grading even when the answer is sufficient, and 4 calls when it is lacking
- Adaptive spends one call on classification, so "normal" costs one more than Naive. Only "easy" saves a search

### Which evidence was passed

![Evidence passed to the answering LLM](../img/impl_evidence_en.png)

- For this question, every method except Graph found the 2 documents it needs (overseas shipping and product A). **This question does not separate the methods**, so it says nothing about which is better
- Graph only knows 3 relations of product A, so the overseas shipping terms are missing from its evidence. Hybrid fills that gap with document search
- Corrective (lacking) and Adaptive (complex) grow to 6 pieces of evidence, some of them unrelated

## 4. Parameters

| Parameter | Default | Where | Reason (from code comments) | Effect of changing it |
|---|---|---|---|---|
| `k` | 3 (4 for Multimodal) | Argument of each class (Graph has none) | Too many adds noise, too few loses information; start around 3 | Figure below |
| `min_score` | None | Argument of each class (Graph has none) | Off by default because the right value depends on the embedding model | Figure below |
| `chunk_size` / `chunk_overlap` | 300 / 30 | `get_sample_chunks` | Balance between keeping context and fine-grained search | Figure below. The 6 sample documents are split into 12 chunks |
| `RECURSION_LIMIT` | 10 | `AgenticRAG` | Keeps cost and time from growing without bound | Figure below |
| `INTERNAL_KEYWORDS` | 24 words | `AdaptiveRAG` | Keeps internal questions from being answered without evidence | More words means fewer questions skip the search |
| `temperature` | 0.0 | `get_llm` | Reduces variation in the output | Not measured (a fake LLM shows no difference) |
| LLM | `gpt-4o-mini` / `llama3.1` | `get_llm` | `llama3.1` supports tool calling | Not measured. Only the Ollama side can be changed by environment variable |
| Embedding | `text-embedding-3-small` / `nomic-embed-text` | `get_embeddings` | Not stated | Not measured. Only the Ollama side can be changed by environment variable |

### k (number of documents retrieved)

![What changes with k](../img/impl_top_k_en.png)

- Left: when the question uses the same words as the document, the right document is found for all 12 questions even at k=1. When it is paraphrased, that drops to 5 at k=3 and 7 at k=6. **Raising k does little to close a gap in wording.** This is with a fake embedding that only sees characters; a real one may narrow the gap
- Right: for the two-topic question, the needed documents are the top 2. Everything from rank 4 down has similarity 0, yet it is still passed to the LLM as k grows

Ties are counted against the right document.

### Minimum similarity (min_score)

![Effect of a minimum similarity](../img/impl_min_score_en.png)

When `min_score` is given, documents among the top k whose cosine similarity is below it are dropped. Measured with k=3 on the same 12 documents and 12 questions of each kind.
"Right" is the number of questions that got the right document, "other" is the average number of other documents passed per question, and "empty" is the number of questions for which nothing was passed.

| `min_score` | Same words: right | Same words: other | Paraphrased: right | Paraphrased: other | Paraphrased: empty |
|---|---|---|---|---|---|
| None | 12 | 2.00 | 5 | 2.58 | 0 |
| 0.05 | 12 | 1.42 | 4 | 1.83 | 2 |
| 0.1 | 12 | 0.67 | 4 | 0.33 | 7 |
| 0.15 | 12 | 0.33 | 2 | 0.08 | 10 |
| 0.2 | 11 | 0.08 | 0 | 0.00 | 12 |
| 0.3 | 9 | 0.08 | 0 | 0.00 | 12 |
| 0.4 | 6 | 0.00 | 0 | 0.00 | 12 |

- For questions in the same words as the document, a minimum of up to 0.15 kept the right document for all 12 while cutting other documents from 2.00 to 0.33 per question
- For paraphrased questions, 0.15 cut the right documents from 5 to 2, and at 0.2 nothing was passed at all. **A minimum alone cannot tell an unrelated document from a right one in different words**
- These values are for a character-bigram embedding and do not carry over to a real embedding model. The value has to be measured with the model and documents in use

When every document is dropped, the evidence section tells the LLM "(該当する資料はありません)" (no matching material).

### Chunking

![Effect of chunking](../img/impl_chunking_en.png)

The 12 documents were joined with newlines into 400 characters and split. The figure counts how often the answer phrase, such as "10000円以上" (10,000 yen or more), stays in one piece.

- Chunks that are too small cut the answer phrase (with `chunk_size` 15 and overlap 1, it survives for 7 of 12 questions)
- More overlap keeps the phrase whole in a neighbouring chunk (with `chunk_size` 15, going from overlap 0 to 6 raises it from 5 to 12 questions), at the cost of more chunks (34 → 43)
- Surviving does not mean being retrieved in the top 3 (the gap between gray and blue)
- At `chunk_size` 150 and above there are 3 chunks or fewer, so retrieving 3 passes the whole text. The 12 of 12 there is not a sign of good retrieval

### The Agentic limit

![Changing the limit of Agentic RAG](../img/impl_agentic_limit_en.png)

At the default of 10, an LLM that never stops is cut off after 5 calls. A run can finish normally with up to 4 rounds of one tool call each.
This was measured with LangGraph 1.3.6; how steps are counted may change between versions.

## 5. HyDE: quality of the hypothetical answer and similarity

![Comparison of similarity in HyDE](../img/impl_hyde_en.png)

The question is "あの端末は水に強い？" (Is that device water-resistant?) and the right document is the one on product A (among the 12 chunks of the 6 sample documents; each value is for the closest chunk). The sentences are translated here; the values were computed on the Japanese originals.

| Text used for the search | Right document | Highest among the others | Rank 1 |
|---|---|---|---|
| The question itself | 0.000 | 0.000 | Undetermined |
| This product is designed to be fine even if it gets wet. | 0.161 | 0.148 | Right (narrowly) |
| This product has waterproof performance and a water-resistant design. | 0.219 | 0.141 | Right |
| This product has IP67 waterproof performance and a water-resistant design. | 0.285 | 0.127 | Right |
| The sentence above + The battery is 3000mAh. | 0.406 | 0.192 | Right |

Rows 1, 2 and 5 are the same sentences and values as the [table in the README](../../README.en.md). The hypothetical answers are fixed sentences, not LLM output.

## 6. Design decisions

| Decision | Reason |
|---|---|
| Wrap evidence in `<資料>` tags and strip the same tags from the body | A minimal measure against instructions embedded in documents or web pages. It cannot prevent them completely |
| Raise an error for an unknown `LLM_PROVIDER` | So that a typo does not send internal documents to OpenAI |
| Fall back to the in-memory store when FAISS is unavailable | So that it works for learning without FAISS. The import is tried first so embeddings are not computed twice |
| Grade with a structured output of sufficient / lacking | Avoids misreading sentences such as "it cannot be called sufficient" |
| Do not read the difficulty label by partial match | So that "not easy" is not read as "easy" |
| Exclude documents already seen from the extra search | Regenerating from the same evidence is pointless |
| Check the letters and digits around a product name | So that "製品ABC" is not mistaken for "製品A" |

## 7. Known limitations

Only what was confirmed by reading and running the code.

**Data and parameters**
- The 6 sample documents (332–397 characters) are split into 12 chunks at `chunk_size=300`. In `main.py`, k=3 passes 3 of the 12, and 6 after Corrective's extra search. This is still too small to measure how hard retrieval is, or its quality
- Chunks after the first may not contain the document title or product name, which makes them harder to find when asking by product name
- The splitter uses LangChain's default separators (blank line, newline, space), which do not include "。". Long Japanese text without newlines is cut mid-sentence

**Retrieval**
- By default there is no minimum similarity. Unrelated documents are passed until there are k of them. `min_score` sets one, but the right value has to be measured for each embedding model
- With FAISS, `min_score` works only for embeddings of length 1 (L2 distance is converted to cosine similarity; an error is raised if the question vector is not of length 1)
- By LangChain's default, FAISS ranks by L2 distance while the in-memory store ranks by cosine similarity. The order is the same for embeddings of length 1, but can differ otherwise. With bigram counts that are not normalized, the top 3 matched for 2 of 7 questions; with normalized ones, 7 of 7 (5 questions undecided because of ties are excluded; computed with numpy, without running FAISS)
- Graph only collects relations directly attached to a node named in the question. It does not go two steps away

**Generation**
- Only Naive is told to answer "no information" when the evidence has no answer
- Corrective corrects only once, and does not grade the regenerated answer
- Adaptive only asks for "2 to 3" smaller questions; nothing enforces it. If the LLM returns 10 lines, it searches 10 times
- Agentic raises an exception when it exceeds the limit and returns no partial result

**Not verified**
- Quality, speed and cost with a real LLM and real embeddings
- Running with FAISS (in the environment used, an application control policy blocked it from loading)
- Real web search, and starting with Docker

## 8. Relation to the papers

Each is a simplified version that takes only the idea; none reproduces the paper's results. Links and details are in [Reference papers](papers.md).

| Method | Paper | What was taken | What was left out |
|---|---|---|---|
| 1. Naive | Lewis et al. 2020 | Generate from retrieved evidence | The DPR + BART models |
| 2. Multimodal | No corresponding paper | | Embedding the images themselves |
| 3. HyDE | Gao et al. 2022 | Search with the embedding of a hypothetical answer | Reproducing the paper's evaluation |
| 4. Corrective | Yan et al. 2024 | Evaluate, then correct | The lightweight evaluator, correction by web search |
| 5. Graph | Edge et al. 2024 | The idea of following relations | Community detection and summarization |
| 6. Hybrid | Sarmah et al. 2024 | Using vectors and a graph together | Reproducing the paper's evaluation |
| 7. Adaptive | Jeong et al. 2024 | Changing strategy by difficulty | Training a classifier |
| 8. Agentic | Yao et al. 2022 (ReAct) | Think → tool → look at the result | The loop is left to `create_agent` |

## 9. Reproducing this

```bash
pip install -r requirements.txt pytest matplotlib
python scripts/measure_rags.py          # measure → docs/data/rag_measurements.json
python scripts/plot_implementation.py   # draw → docs/img/impl_*.png (Japanese and English)
pytest                                  # also checks the recorded values against the code
```

No API key or network is needed. Drawing the figures needs a Japanese font (Yu Gothic or Meiryo).

- Measured data: [data/rag_measurements.json](../data/rag_measurements.json)
- Function names used in the figures: [scripts/flow_spec.py](../../scripts/flow_spec.py) (tests check that each name exists in the code)
- In the measurements, tied documents are kept in the order they were added. The original in-memory store does not guarantee an order for ties

Related: [Guide to each method](rag_architectures.md) / [Reference papers](papers.md) / [Q&A table](rag_qa.md)
