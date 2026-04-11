# B_retrieval

## Description

This folder contains the code related to the retrieval phase of the RAG pipeline.

The retrieval phase is responsible for:
- embedding user queries (using files contained in the `A_indexing/` folder)
- querying a vector database containing precomputed document embeddings
- returning the top-k most relevant document chunks for each query

Retrieval is performed using ChromaDB and similarity search.

---

## Contents

- `retrievers.py`  
  Contains retrieval functions used to embed queries and return the top-k
  most relevant document chunks from a ChromaDB collection.

---

## Note

Please refer to each file of this folder for more explanations.