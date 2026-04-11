# Ask the Migration Reports: A RAG Chatbot

Author: Renuka SINGH VIRK

Supervisors: Prof. Daniel GATICA-PEREZ, David ALONSO DEL BARRIO, Ravinithesh ANNAPUREDDY

IDIAP Social Computing Group, Fall Semester 2025

<br/>

## Abstract

This project is carried out in the context of the [ELIAS project use case 4](https://elias-ai.eu/) of the European Commission, which aims to mitigate misinformation around migration in the European Union and to support migrants, refugees and students. The work focuses on facilitating information verification and retrieval from authoritative EU migration sources, specifically the European Migration Network (EMN) country factsheets. These factsheets provide yearly summaries of recent migration policy developments across EU Member States. Currently, information retrieval from these reports relies primarily on manual consultation of PDF documents or on general-purpose generative artificial intelligence platforms. While the former is time-consuming and often inaccessible to non-expert users, the latter may produce hallucinated, outdated, or untraceable information. To address these limitations, this project explores a Retrieval-Augmented Generation (RAG) approach and develops an LLM-based chatbot web application that enables natural language querying of the EMN country factsheets while grounding answers in the underlying reports. The proposed system is evaluated in terms of retrieval and generation performance. Results show that the chatbot is able to retrieve relevant information when available, filter out irrelevant content, and provide access to the sources used to generate each answer.

<br/>

## Structure
- `data/`: Contains datasets, intermediate artifacts, and generated outputs.
  - `chroma/`: Persistent ChromaDB collections, must be built.
  - `plots/`: Figures generated during experiments and evaluations.
    - `A_retrieval/`: Figures generated during retrieval stage.
        - `heatmap_all_metrics_new.pdf`: recall@1,3,5,10 and MAP for each embedding model, with and without metadata incorporation inside the text.
        - `heatmap_all_metrics_new.png`
        - `heatmap_e5_large_v2_metadata_rewriting.pdf`: Comparison of recall@1,3,5,7,10 and MAP for `intfloat/e5-large-v2` with and without query rewriting, with and without metadata incorporation, and with and without both.
        - `heatmap_e5_large_v2_metadata_rewriting.png`
        - `heatmap_e5_large_v2_similarity_new.pdf`: recall@10 and MAP for `intfloat/e5-large-v2` with metadata incorporation inside the chunks, for three distance metrics: cosine, l2 and inner product.
        - `heatmap_e5_large_v2_similarity_new.png`
        - `heatmap_model_means_highres_new.pdf`: recall@10 and MAP for each embedding model, with and without metadata incorporation inside the text.
        - `heatmap_model_means_highres_new.png`
        - `heatmap_queries_AP_highres_new.pdf`: MAP per query for each embedding model, with and without metadata incorporation inside the text.
        - `heatmap_queries_AP_highres_new.png`
        - `heatmap_queries_Recallat10_highres_new.pdf`: recall@10 per query for each embedding model, with and without metadata incorporation inside the text.
        - `heatmap_queries_Recallat10_highres_new.png`
        - `precision_vs_recall_new_rewriting.pdf`: precision versus recall for `intfloat/e5-large-v2` with metadata incorporation inside the text and rewriting, and k=[1,2,3,4,5,6,7,8,9,10].
        - `precision_vs_recall_new_rewriting.png`
        - `precision_vs_recall_new.pdf`: precision versus recall for `intfloat/e5-large-v2` with metadata incorporation inside the text, and k=[1,2,3,4,5,6,7,8,9,10].
        - `precision_vs_recall_new.png`
    - `B_generation/`: Figures generated during generation stage.
        - `generation.pdf`: Midterm presentation plot for preliminary analysis.     
        - `generation.png`
  - `processed/`: Generated results, evaluation outputs, and logs.
    - `cosine_difference_models.csv`: Cosine similarity difference between various generation models (after bootstrap).
    - `cosine_similarities.csv`: Cosine similarity scores per query for each combination of models (e.g. comparing answers of llama3.1 and gemma3 for query 1,2...,23, etc.).
    - `df_cosine_bootstrap.csv`: Cosine similarity scores per model and for all answerable question (after bootstrap).
    - `manual_difference_models.csv`: Manual ratings between various generation models (after bootstrap).
    - `no_context_filtering_answers.csv`: LLM answers when context filtering is not performed.
    - `rag_history.jsonl`: History of every run of the function in `run_rag.py`, will be created when the function is first called.
    - `retrieval_per_query_all_models.csv`: Retrieval scores (precision, recall, f1, MRR, MAP) for each embedding model and query. This file is created when running the `notebooks/A_retrieval/retrieval_evaluation.ipynb` notebook.
    - `retrieval_recall_map.csv`: Overall mean retrieval scores (recall@1,3,5,10 and MAP) across all queries, for all embedding models with and without metadata incorporation.
  - `starters/`: Starting datasets.
    - `df_emn_country_factsheets_2012_2023_new.csv`: DataFrame of EMN Country Factsheets, with each row corresponding to a subsection of a report. Columns include 'country', 'year', 'section', 'subsection', 'content', 'grouped_title_section'.
    - `generation_eval.csv`: Manual ratings of generated answers for `llama3.1`, `gemma3`, `mistral-small-3.1` and `gpt-oss`. Columns include 'Query_ID', 'rater_name', 'llm' (either one mentionned earlier), 'question' (question the LLM answered), 'reference_answer' (manually written), 'llm_answer' (LLM output answer), and 'human_score' (score given by manual rater, from 1 to 5)
    - `queries_retrieval.csv`: Queries used to evaluate the retrieval phase, with columns 'Level' (ignored), 'Query' (str), 'Answer' (str)
    - `queries.csv`: Queries used to evaluate the generation phase and overall pipeline, it contains some modifications to the `queries_retrieval.csv` file, with added questions. Columns include 'Level' (ignored),'Query' (str), 'Answer' (str, ID of the rows in `df_emn_country_factsheets_2012_2023_new.csv` containing the answer to the question), 'Textanswer' (str, manually written answer).
  - `README.md`: Describes the current folder.

- `documents/`: Report, presentations and project description.
  - `manual_rating/`: Contains all documents related to the manual evaluation steps.
    - `Rating Guidelines.pdf`
    - `ratings_samples.xlsx`
    - `README.md`
  - `presentations/`: Contains all presentations from the whole semester.
    - `RAG_midterm_presentation.pdf`
    - `RAG_presentation.pdf`
    - `README.md`
  - `project_description/`: 
    - `Ask the Migration Reports.pdf`
    - `README.md`
  - `report`: Contains all files necessary to build the final report.
    - `README.md`
  - `README.md`: Describes the current folder.


- `notebooks/`: Contains Jupyter notebooks used for experimentation, evaluation, and qualitative analysis.
  - `A_retrieval/`:
    - `README.md`: Describes the current subfolder.
    - `retrieval_evaluation.ipynb`: Evaluates retrieval performance across multiple embedding models, with and without metadata. This notebook is meant to be run on Google Colab.
    - `retrieval_evaluation_query_rewriting.ipynb`: Evaluates the impact of query rewriting on retrieval performance for the best-performing embedding model.
  - `B_generation/`:
    - `README.md`: Describes the current subfolder.
    - `generation_experiments.ipynb`: Explores different generation models and prompt verions.
    - `generation_evaluation.ipynb`: Evaluates generated answers against reference answers using cosine similarity and bootstrap.
  - `C_RAG/`:
    - `README.md`: Describes the current subfolder.
    - `test_pipeline.ipynb`: Runs the full end-to-end RAG pipeline.
    - `add_new_dataset.ipynb`: Explains how to change the dataset used.
  - `README.md`: Describes the current folder.

- `src/`: Contains all the functions of the RAG pipeline, organized in chronological order of execution.
  - `A_indexing/`: Preprocessing, chunking, embedding, and vector store creation.
    - `pre_retrieval.py`: Text preprocessing and chunking.
    - `embedder.py`: Code to load embedding models.
    - `build_chromadb.py`: ChromaDB collection creation and configuration.
    - `indexer.py`: Logic for generating and storing embeddings.
    - `README.md`: Describes the current subfolder.
  - `B_retrieval/`: Query embedding and document retrieval.
    - `README.md`: Describes the current subfolder.
    - `retrievers.py`: Functions to embed queries and retrieve top-k
      chunks from ChromaDB.
  - `C_generation/`: Prompt construction and answer generation.
    - `generator.py`: Generates answers using LLMs.
    - `prompt_builder.py`: Builds prompts from retrieved context.
    - `README.md`: Describes the current subfolder.
  - `D_RAG/`: End-to-end pipeline orchestration.
    - `rag_pipeline.py`: Executes the full RAG pipeline from query to answer.
    - `README.md`: Describes the current subfolder.
  - `E_common/`: Shared files and evaluation code.
    - `augmentations.py`: Query rewriting and context filtering functions.
    - `evals.py`: Retrieval and generation evaluation metrics.
    - `helpers.py`: Helper functions for evaluation and analysis.
    - `README.md`: Describes the current subfolder.
  - `__init.py__`: Blank file to avoid problems with empty folders.
  - `README.md`: Describes the current folder.   

- `webapp/`: Contains a minimal WebApp to show the final project results.
  - `index.html`: Frontend interface.
  - `main.py` : FastAPI backend.
  - `README.md`: Describes the current subfolder, with instructions to test the WebApp. 
  - `style.css`: Styling for the WebApp.

- `.env`: Save your GPUStack token (or OpenAI API key) in this file as `IDIAP_API_KEY="<your-token>"`.
- `.gitattributes`
- `.gitignore`
- `poetry.lock`
- `pyproject.toml`
- `README.md`: The file you're currently reading!


<br/>

## Installation and Usage

### Installation

This project uses Poetry for dependency management.

If Poetry is not installed, install it using:

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

Then install the project dependencies:
```bash
poetry install
```

Create a `.env` in the project root and add your OpenAI API key (or GPUStack token):
```python
IDIAP_API_KEY="<your-token>"
```

### Sequence of execution
Follow the steps below to regenerate all plots and files:
1. Run `notebooks/A_retrieval/retrieval_evaluation.ipynb` in **Google Colab** to regenerate all the plots in `data/plots/A_retrieval/` (except the four ending in either `_rewriting.png` or `_rewriting.pdf`) and regenerate the `data/processed/retrieval_per_query_all_models.csv` and `retrieval_recall_map.csv` files. You may download these and place them in your local project, but do NOT download the folders under `data/chroma/`.
2. Run `notebooks/A_retrieval/retrieval_evaluation_query_rewriting.ipynb` locally to regenerate the 
3. Run `notebooks/B_generation/generation_experiments.ipynb` to regenerate `data/processed/no_context_filtering_answers.csv`.
4. Run `notebooks/B_generation/generation_evaluation.ipynb`
5. Run `notebooks/C_RAG/test_pipeline.ipynb` with a question of your choosing to test the RAG pipeline.

### Test the WebApp
To test the WebApp:
1. Connect to GPUStack and make sure `llama3.1 (8B)` and `gemma3 (12B)` are running.
2. Go to `webapp/main.py` and modify the variable `idiap_token` on line 48 by your own token (`"gpustack_..."`) 
3. Run the following command in the project terminal:

    ```bash
    poetry run uvicorn webapp.main:app --reload
    ```
4. Open `index.html`.
5. You're good to go :-)

## Acknowledgments

This project structure and README is inspired by that of [Ravinithesh](https://github.com/ravinitheshreddy)'s [semester project](https://github.com/ravinitheshreddy/IMAJ-childrens-drawings/tree/main). I warmly thank him for sharing his work with me. 

## License

Ask the Migration Reports: A RAG Chatbot - [Renuka SINGH VIRK](https://github.com/renukasinghvirk)

Copyright (c) 2026 EPFL 