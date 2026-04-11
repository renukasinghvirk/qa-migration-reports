# B_generation

## Description

This folder contains Jupyter notebooks related to experiments and evaluation of the generation phase of the RAG pipeline.

These notebooks are used to analyze the behavior of different generation models, prompt variants, and to generate the LLM answers of models `llama3.1`, `gemma3`, `mistral-small-3.1`, `gpt-oss`, which were then manually rated.

---

## Contents

- `generation_experiments.ipynb`  
  This notebook is used to experiment with different generation models and prompt versions.
  Please run this notebook prior to running `generation_evaluation.ipynb` as it is necessary to generate the file `no_context_filtering_answers.csv` used in the evaluation notebook.

- `generation_evaluation.ipynb`  
  This notebook is used to evaluate generated answers against reference answers using similarity-based metrics.

---

## Note

Please see `src/C_generation/` for more information.
