🌐 **English** | [日本語](../rag_qa.md)

# RAG Q&A Table

A Q&A table collecting questions and answers about each architecture under `rag/`.
Whenever a question comes up about the implementation or a design decision, it is added here.

| No. | Question | Answer (summary) | Related docs / implementation |
|---|---|---|---|
| 1 | If I register documents in the DB up front in a way that makes them easy to hit in retrieval, is Naive RAG good enough? | Work on the ingestion side (chunking, adding metadata, simplifying wording) helps retrieval accuracy, but some problems remain that it cannot solve. Naive RAG cannot handle the following: (1) the vocabulary of the question and the documents diverges (→ HyDE RAG); (2) the retrieval results themselves may be insufficient or wrong (→ Corrective RAG); (3) the question is about relationships between entities (→ Graph RAG / Hybrid RAG); (4) question difficulty varies widely (→ Adaptive RAG); (5) information sources other than the internal DB are needed (→ Agentic RAG). For a simple FAQ use case where each question maps one-to-one to an answer, Naive RAG with careful up-front registration is enough. | [rag/naive_rag.py](../../rag/naive_rag.py)<br>[docs/rag_architectures.md](rag_architectures.md) |

## Note: Criteria for judgment

When adding a Q&A entry, it is easier to classify if you sort out "why Naive RAG is not enough / is enough" from the following angles.

- Does the vocabulary of the question match the vocabulary of the documents? (→ HyDE)
- How much risk of a wrong answer is acceptable? (→ Corrective)
- Is it a question about "relationships"? (→ Graph/Hybrid)
- Does question difficulty vary? (→ Adaptive)
- Are information sources other than the internal DB needed? (→ Agentic)
