# D_RAG

## Description

This folder contains the code responsible for orchestrating the full RAG pipeline, and is thus the final result of the whole project.

The RAG pipeline combines preprocessing, indexing, retrieval, and generation steps to answer user questions using the EMN Country Factsheets dataset.

---

## Contents

- `rag_pipeline.py`  
  This file contains the main function that runs the entire RAG pipeline, from data loading and chunking to retrieval prompt construction, answer generation, and result logging.

---

## Functionality Overview

The RAG pipeline performs the following steps:
1. Load the EMN Country Factsheets dataset.
2. Apply preprocessing and text chunking.
3. Generate or load embeddings in a persistent ChromaDB collection.
4. Retrieve the top-k most relevant document chunks for a given query.
5. Build a generation prompt from the retrieved context (with context filtering although it is optional).
6. Generate a final answer using an LLM.
7. Save a history of the run for later analysis.

---

## Note

Please refer to each file of this folder for more explanations.