🌐 **English** | [日本語](../papers.md)

# Reference Papers

These are the papers each architecture is based on. Titles, authors, and submission dates were checked on the arXiv abstract pages (2026-12-25).
**The implementations are not faithful reproductions of the papers.** They are simplified versions meant to let you experience the ideas in small pieces of code; they do not reproduce the evaluation results in the papers.

| # | Architecture | Paper | arXiv | Submitted | Relation to this repository |
|---|---|---|---|---|---|
| 01 | Naive RAG (basic form) | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | [2005.11401](https://arxiv.org/abs/2005.11401) | 2020-05 | Only the basic form of "retrieve, pass the evidence, generate". The paper's model (DPR + BART) is not used |
| 03 | HyDE | Gao et al., *Precise Zero-Shot Dense Retrieval without Relevance Labels* | [2212.10496](https://arxiv.org/abs/2212.10496) | 2022-12 | The core part: retrieving with the embedding of a hypothetical answer (HyDE is the method name in the paper) |
| 04 | Corrective RAG | Yan et al., *Corrective Retrieval Augmented Generation* | [2401.15884](https://arxiv.org/abs/2401.15884) | 2024-01 | Simplifies the paper's "retrieval evaluator + correction" into LLM self-grading + additional retrieval with a rewritten question. Does not include the paper's lightweight evaluator or correction via web search |
| 05 | Graph RAG | Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization* | [2404.16130](https://arxiv.org/abs/2404.16130) | 2024-04 | Only the idea of "following relations". Does not include the paper's community detection or summarization (a small hand-written graph) |
| 06 | Hybrid RAG | Sarmah et al., *HybridRAG: Integrating Knowledge Graphs and Vector Retrieval Augmented Generation for Efficient Information Extraction* | [2408.04948](https://arxiv.org/abs/2408.04948) | 2024-08 | Only the point of using both vector retrieval and graph retrieval as evidence |
| 07 | Adaptive RAG | Jeong et al., *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity* | [2403.14403](https://arxiv.org/abs/2403.14403) | 2024-03 | Switching strategy by question difficulty. The paper trains a classifier; here an LLM does the classification |
| 08 | Agentic RAG | Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* | [2210.03629](https://arxiv.org/abs/2210.03629) | 2022-10 | The origin of the "think → call a tool → observe the result" loop. The implementation is LangChain's `create_agent` |

Related papers worth reading:

| Paper | arXiv | Content |
|---|---|---|
| Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* | [2310.11511](https://arxiv.org/abs/2310.11511) | The model itself decides whether retrieval is needed and judges answer quality while generating. Close in motivation to Corrective RAG |
| Gao et al., *Retrieval-Augmented Generation for Large Language Models: A Survey* | [2312.10997](https://arxiv.org/abs/2312.10997) | An organization of Naive / Advanced / Modular RAG. Useful for getting the big picture |

02 Multimodal RAG is not mapped to any specific paper (it is a simplified version that treats image captions as text).
