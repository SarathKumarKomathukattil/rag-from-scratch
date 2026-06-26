# RAG from Scratch — Querying My MSc Dissertation

A Retrieval-Augmented Generation (RAG) pipeline built from scratch (no LangChain / LlamaIndex), running locally on a 4 GB laptop GPU, that answers questions about my own MSc dissertation on autonomous vehicle perception.

The goal: understand RAG's internals end-to-end before reaching for frameworks — PDF parsing → chunking → embeddings → semantic search → prompt augmentation → local LLM generation.

## Why query my own dissertation?

To prove retrieval actually works. If the document is something an LLM already memorized (e.g. Wikipedia), a correct answer proves nothing. My dissertation contains results that exist **nowhere** in any model's training data — so a correct answer can *only* come from retrieval.

## Example: Verifiable Retrieval

**Query:** What were the ENet segmentation mIoU results for lanes?

![RAG terminal output](RAG_result.png)

The answer (**93.73%**) matches the exact figure in my dissertation (Section 4.2.4, p. 66) — a number the base model could not have known:

![Source table from dissertation](RAG_query.png)

## Pipeline
