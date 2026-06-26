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

## Pipeline

**PDF → Chunk → Embed → Store (CSV) → Retrieve → Augment → Generate → Answer**

1. **Parse** — extract text from the PDF (PyMuPDF)
2. **Chunk** — split into sentence groups (spaCy, ~10 sentences/chunk)
3. **Embed** — encode chunks into 768-dim vectors (`all-mpnet-base-v2`)
4. **Store** — save embeddings to CSV, reload as a GPU tensor
5. **Retrieve** — embed the query, rank chunks by dot-product similarity (`torch.topk`)
6. **Augment** — inject retrieved chunks as context into a chat prompt
7. **Generate** — local LLM (`Qwen2.5-0.5B-Instruct`) produces a grounded answer

## Verified Results

| Query | Answer | Source |
|-------|--------|--------|
| ENet mIoU (lanes)? | 93.73% | p.66 |
| Sim-to-real mAP degradation? | 99.44% → 92.87% | ✓ |

## Stack

- **Embedding model:** sentence-transformers `all-mpnet-base-v2` (768-dim)
- **LLM:** Qwen2.5-0.5B-Instruct (float16, runs on 4 GB VRAM)
- **PDF parsing:** PyMuPDF
- **Sentence splitting:** spaCy
- **Compute:** PyTorch + CUDA (NVIDIA RTX 2050, 4 GB)

## Setup

​```bash
pip install -r requirements.txt
python rag_from_scratch.py
​```

First run downloads the embedding model and Qwen2.5-0.5B, then builds embeddings (cached to CSV). Later runs load from cache. Semantic search over 177 chunks completes in <1 ms on GPU.

## Running on constrained hardware

The original approach targets a 24 GB GPU with Gemma 7B. I adapted it for a 4 GB laptop by:
- switching to Qwen2.5-0.5B-Instruct in float16
- using `device_map="auto"` for CPU offload safety
- adapting the chat template and decode logic for Qwen's token format

## What I learned

- Why query and documents must be embedded by the **same** model
- How CSV serialization turns arrays into strings (and the parse-back step)
- The retrieve → augment → generate flow that defines RAG
- **Limitation:** retrieves well from prose but loses structure from tables (PDF table extraction flattens rows/columns). The small 0.5B model also sometimes returns one fact instead of synthesizing several. Table-aware extraction and a larger model are the next improvements.

  
## Next steps

- Rebuild with LangChain to compare framework vs from-scratch
- Add table-aware extraction for structured data
- Try Qwen2.5-1.5B for more complete multi-fact answers
