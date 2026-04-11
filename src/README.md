# Source Code (`src`)

This folder contains the source code of the project, organized according to the different stages of the RAG pipeline. The subfolders are ordered according to the chronological execution of the RAG pipeline.

Each subfolder corresponds to a specific phase of the pipeline or to shared
utilities used across multiple phases.

---

## Structure

- `A_indexing/`  
  This folder contains all the files related to data preprocessing, text chunking, embedding generation,
  and construction of the vector database.

- `B_retrieval/`  
  This folder contains all the files responsible for embedding user queries and retrieving the most relevant
  document chunks from the vector store.

- `C_generation/`  
  This folder contains all the files related to prompt construction and answer generation using LLMs.

- `D_RAG/`  
  This folder contains the orchestration code that combines indexing, retrieval, and generation into an end-to-end RAG pipeline.

- `E_common/`  
  This folder contains the additional files related to evaluation, augmentation steps or else (which did not fit elsewhere).

---

## Note

Please refer to each subfolder `README.md` for more explanations.