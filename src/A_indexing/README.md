# A_indexing

## Description

This folder contains all `.py` files related to the indexing and pre-retrieval phases of the RAG pipeline.

The indexing phase contains the following steps:
- adding the token and word counts to a pd.DataFrame
- performing chunking of long texts
- loading embedding functions using either IDIAP's GPUStack models, SentenceTranformers (used in final version), or Hugging Face. 
- computing vector embeddings and storing them in a ChromaDB collection, which is also created or loadded.

---

## Contents

- `build_chromadb.py`  
  Contains functions to generate a collection name and load an existing persistent ChromaDB collection, or create a new 
  persistent ChromaDB collection based on the previously generated name.

- `embedder.py`  
  Contains the function to create and return an embedding function.

- `indexer.py`  
  Contains a function that builds or reuses a persistent ChromaDB collection and adds precomputed embeddings to it.

- `pre_retrieval.py`  
  Contains preprocessing steps such as word and token count computation and addition to pd.DataFrame, 
  and chunking.

---

## Note

Please refer to each file of this folder for more explanations.