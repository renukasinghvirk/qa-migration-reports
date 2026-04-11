# C_generation

## Description

This folder contains the code related to the generation phase of the RAG pipeline.

The generation phase is responsible for:
- constructing the generation prompt from retrieved document chunks and user queries
- generating answers using LLMs
- applying context filtering before generation (optional, used in final version)

---

## Contents

- `generator.py`  
  This file contains the function used to generate text from a prompt using 
  a GPUStack deployed model. It also contains an older function which works with
  the HuggingFace API.

- `prompt_builder.py`  
  This file contains the function necessary to build the prompt that will be given to the generation model.

---

## Note

Please refer to each file of this folder for more explanations.