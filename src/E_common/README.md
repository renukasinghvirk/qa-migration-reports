# E_common

## Description

This folder contains utility code shared across multiple stages of the RAG pipeline, and which did not fit elsewhere.

---

## Contents

- `augmentations.py`  
  This file contains functions for the augmentations of the RAG pipeline, including:
  - query rewriting using an LLM (`llama3.1`)
  - context ranking and filtering

- `evals.py`  
  This file contains evaluation functions for the retrieval and generation stages, including:
  - standard information retrieval metrics (Precision@K, Recall@K, F1@K, MRR, MAP)
  - cosine similarity evaluation of generated answers
  - bootstrap confidence interval estimation

- `helpers.py`  
  This file contains helper functions used during evaluation, such as extracting generated answers and computing similarity scores across multiple models.

---

## Note

Please refer to each file of this folder for more explanations.