import sys
sys.path.append("../..")
from src.B_retrieval.retrievers import *
from src.C_generation.prompt_builder import *
from src.C_generation.generator import *
from src.E_common.augmentations import *
import pandas as pd
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional
import os
from dotenv import load_dotenv

api_key = os.getenv("IDIAP_API_KEY")

BASE_DIR = Path(__file__).resolve().parents[2]   # qa-migration-reports
DATA_PATH = BASE_DIR / "data" / "starters" / "df_emn_country_factsheets_2012_2024.csv"

def run_rag(user_question, 
            collection_name="2012_2024_emn_factsheets", 
            hf_token=None, 
            idiap_token=api_key, 
            prompt_version="v8", 
            top_k=10, 
            embed_idiap=False, 
            gen_idiap=True, 
            overwrite=False, 
            chunking_method=overlapping_chunking, 
            metadata_in_text=True, 
            max_token_per_chunk=512, 
            overlap_ratio=0.15, 
            emb_function="intfloat/e5-large-v2", 
            generation_model="gemma3", 
            history_path: str | None = None, 
            config= {
                "hnsw": {
                    "space": "cosine",         
                    "ef_construction": 200,   
                    "ef_search": 200,         
                    "max_neighbors": 32        
                }
            }, 
            preloaded_model=None,
        preloaded_tokenizer=None,
        max_new_tokens: int = 200,
        temperature: float = 0.0,
        do_sample: bool = False,
        verbose=False,
        rewrite=False,
        filter_context=True,
        ranking_model_name='llama3.1'):
    """This function answers a question using the EMN Country Factsheets, 
    and using Retrieval-Augmented Generation (RAG).

    The following steps are performed:
    1) Load the EMN dataset
    2) Perform text chunking
    3) Generate or load embeddings in a ChromaDB collection
    4) Retrieve the top-k relevant chunks for the question
    5) Build a generation prompt
    6) Provide a final answer using an LLM
    7) Save a history of the run in a .jsonl 

    Parameters
    ----------
    user_question : str
        Question posed by the user.
    collection_name : str
        Base name of the ChromaDB collection (e.g. 'emn_final').
    hf_token : str
        Hugging Face token.
    idiap_token : str
        GPUStack token used for embedding, ranking, or generation.
    prompt_version : str
        Prompt template version passed to the prompt builder.
    top_k : int
        Number of top retrieved chunks to use as context.
    embed_idiap : bool
        Set to True to use GPUStack deployed model for embedding step.
    gen_idiap : bool
        Set to True to use GPUStack deployed model for generation step.
    overwrite : bool
        Set to True to overwrite existing Chroma collection.
    chunking_method : callable
        Chunking function used to split long texts into smaller ones.
    metadata_in_text : bool
        Set to True to include metadata in the chunks.
    max_token_per_chunk : int
        Maximum number of tokens allowed per chunk.
    overlap_ratio : float
        Ratio of overlap between consecutive chunks.
    emb_function : str
        Name of the embedding model to use.
    generation_model : str
        Name of the LLM used for answer generation.
    history_path : str
        Path to a jsonl file where run history is saved.
    config : dict
        Configuration dictionary for the Chroma vector store (e.g. HNSW parameters).
    preloaded_model : optional
        Preloaded generation model (not unused in final version).
    preloaded_tokenizer : optional
        Preloaded tokenizer (currently unused in final version).
    max_new_tokens : int
        Maximum number of tokens generated in the answer.
    temperature : float
        Sampling temperature for generation, 0.0 being more deterministic.
    do_sample : bool
        Set to True to sample during generation.
    verbose : bool
        Set to True for debugging.
    rewrite : bool
        Set to True to rewrite the user query before retrieval.
    filter_context : bool
        Set to True to apply context filtering step.
    ranking_model_name : str
        Name of the LLM used to rank and filter context chunks.

    Returns
    -------
    results : dict
        Retrieval results returned by Chroma. Each key maps to a list of length
        n_queries, where each element is a list of the top-k retrieved items for
        that query. 
    answer : str
        Final generated answer.
    context_str : str
        The context passed to the generation model.
    """
    if verbose:
        print(user_question)
    # <=========================== 0. Load EMN dataset ============================>
    df = pd.read_csv(DATA_PATH)
    
    if verbose:
        print("Successfully loaded EMN dataset :)")
    # <======================= 1. Add word and token counts =======================>
    df = add_counts(df)
    
    if verbose:
        print("Successfully added counts :)")
    # <===================== 2. Generate chunks and metadatas =====================>
    # In case we decide to put metadata inside the text
    if metadata_in_text:
        # Add combined column
        if "Combined" in df.columns:
          df = df.drop(columns=["Combined"])

        # create new column 'Combined'
        df['Combined'] = df.drop(columns=['grouped_title_section']).astype(str).agg(' '.join, axis=1)
        # Generate chunks and metadata
        chunks, metadatas = chunk_combined_df(chunking_method, df)   
    else:
        # Generate chunks and metadata
        chunks, metadatas = chunk_df(chunking_method, df)
    
    if verbose:
        print("Chunks and metadatas generation successful :)")
    # <================== 3. Generate or get chromadb collection ==================>
    # Generate collection given specified embedding function
    # If collection already exists, get collection
    collection = generate_embeddings(
    chunks=chunks, metadatas=metadatas,
    base_name=collection_name,
    emb_model=emb_function,
    embed_idiap=embed_idiap,
    hf_token=hf_token,
    overwrite=overwrite,
    config=config, 
    verbose=verbose,
    gpu_token=idiap_token
    )
    
    if verbose:
        print(f"Successfully generated collection {collection_name} using embedding model {emb_function} :)")
    # <========================= 4. Retrieve top k chunks =========================>
    # Retrieve top k chunks
    if verbose:
      print(f"User question is: {user_question}")
    if rewrite:
        user_question = rewrite_query(user_question=user_question, token=idiap_token)
    if verbose:
        print(f"Rewritten query: {user_question}")
    results = retrieve(queries_df=[user_question], collection=collection, emb_model=emb_function, hf_token=hf_token, top_k=top_k, embed_idiap=embed_idiap, verbose=verbose)


    if verbose:
        print(f"IDs of chunks: {results['metadatas'][0][0]}")
        print(f"Successfully retrieved top-{top_k} chunks from collection {collection_name} :)")
    # <======================== 5. Build prompt (v1 or v2) ========================>
    gen_prompt, context_str = build_prompt(results, user_question, prompt_version, verbose=verbose, filter_context=filter_context, ranking_model_name=ranking_model_name, token=idiap_token)
    
    if verbose:
        print(f"Successfully built prompt using {prompt_version} :)")
        print(f"The prompt is as follows:\n")
        print(gen_prompt)
        print(f"Context str: {len(context_str)}")
    # <============================= 6. Generate answer ============================>
    # Use GPUSTACK at IDIAP
    if (len(context_str)<=5):
        answer = "The information necessary to address your request is either not provided in the reports, or the request as stated is unclear."
    elif gen_idiap:
        answer = generate_answer_from_prompt_openai(prompt=gen_prompt, model_name=generation_model, gpu_token=idiap_token)
    # Use Google Colab or local via HF token
    else:
        answer = generate_answer_from_prompt(gen_prompt, generation_model, hf_token=hf_token)

    if verbose:
        print(f"Successfully generated answer using {generation_model} :)")
    # <============================== 7. Save historic =============================>
    if history_path is None:
        history_path = BASE_DIR / "data" / "processed" / "rag_history.jsonl"
    else:
        history_path = Path(history_path)
    
    docs = results.get("documents", [[]])[0] if results.get("documents") else []
    metas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []

    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": user_question,
        "answer": answer,
        "embedding_model": emb_function,
        "generation_model": generation_model,
        "prompt_version": prompt_version,
        "prompt": gen_prompt,
        "retrieved_documents": docs,
        "retrieved_metadatas": metas,
        "gen_params": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": do_sample
        }
    }

    hp = Path(history_path)
    hp.parent.mkdir(parents=True, exist_ok=True)
    with hp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        
    if verbose:
        print(f"Successfully saved results in {history_path}")
    
    if verbose:    
        print(answer)
    return results, answer, context_str

