# A_retrieval

## Description

This folder contains Jupyter notebooks related to experiments and evaluation of the retrieval phase of the RAG pipeline.

These notebooks are used to analyze retrieval performance for various embedding models, decide whether to include metadata, and assess the impact of query rewriting.

---

## Contents

- `retrieval_evaluation.ipynb`  
  This notebook is used to evaluate retrieval performance for the following embedding models:
    - `intfloat/e5-small-v2`
    - `intfloat/e5-base-v2`
    - `intfloat/e5-large-v2`
    - `sentence-transformers/all-mpnet-base-v2`
    - `embeddinggemma-300m`
    - `nomic-ai/nomic-embed-text-v1.5`
    
  with and without metadata incorporation in the text. 

  Retrieval performance is determined by recall@10 and MAP.

  Please run this notebook on Google Colab, it will take about 1.5 hours with L4 GPU.

  Then, export the `data/processed/retrieval_per_query_all_models.csv` and `data/processed/retrieval_recall_map.csv`  new files as well as the new plots generated in `data/plots/A_retrieval/`.
  However, do NOT export the chroma folder, which must be empty to run the next notebook:

- `retrieval_evaluation_query_rewriting.ipynb`  
  This notebook focuses on the best embedding model, i.e. `intfloat/e5-large-v2` to determine whether query rewriting improves retrieval performance or not.

  Please run this notebook locally as it requires GPUStack deployed models, it will take about 2 hours depending on the computer.

---

## Note

Please see `src/B_retrieval/` and `src/E_common/` for more information on retrieval functions and evaluation functions.
