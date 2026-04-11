# retrievers.py
# This file contains the functions necessary to embed queries and return the top-k chunks
import pandas as pd, json
import numpy as np
import sys
sys.path.append("../..")
from src.A_indexing.pre_retrieval import *
from src.A_indexing.indexer import *
from chromadb.utils import embedding_functions
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from sentence_transformers import SentenceTransformer
from src.A_indexing.embedder import load_embedder
from src.E_common.augmentations import *

def retrieve(
    queries_df,
    collection,
    emb_model,
    hf_token=None,
    top_k=10,
    gpu_token=None,
    ids=False,
    distances=True,
    documents=True,
    embeddings=False,
    metadatas=True,
    embed_idiap=False,
    verbose=False
):
    """Thie function retrieves the top_k most relevant chunks (for one or more queries) using manual query embeddings.
   
   
    Parameters
    ----------
    queries_df : list[str] or pd.DataFrame
        Queries to retrieve documents for. For DataFrames, a column
        "Query" must be present.
    collection : chromadb.Collection
        Chroma collection containing precomputed document embeddings.
    emb_model : str
        Name of the embedding model to use.
    hf_token : str
        Hugging Face token.
    top_k : int
        Number of most relevant chunks to retrieve per query.
    gpu_token : str
        GPUStack token.
    ids, distances, documents, embeddings, metadatas : bool
        Set to True to include in the results.
    embed_idiap : bool
        Set to True to use GPUStack deployed embedding model.
    verbose : bool
        Set to True for debugging. 

    Returns
    -------
    results : dict
        Retrieval results returned by Chroma. Each key maps to a list of length
        n_queries, where each element is a list of the top-k retrieved items for
        that query. Keys included depend on the boolean include flags.
    """
    # --- 1. Extract query strings ---
    if isinstance(queries_df, pd.DataFrame):
        queries = queries_df["Query"].tolist()
    else:
        queries = queries_df

    # --- 2. Load universal embedder ---
    if verbose:
        print(f"Loading embedding model for queries: {emb_model}")
    embed = load_embedder(emb_model, hf_token=hf_token, embed_idiap=embed_idiap, token=gpu_token)

    # --- 3. Apply E5-style prefix if needed ---
    if "e5" in emb_model.lower():
        queries = [f"query: {q}" for q in queries]

    # --- 4. Compute embeddings manually ---
    query_embeddings = embed(queries)
    query_embeddings = np.array(query_embeddings).tolist()

    include = [
        x
        for x, flag in {
            "ids": ids,
            "distances": distances,
            "documents": documents,
            "embeddings": embeddings,
            "metadatas": metadatas,
        }.items()
        if flag
    ]

    # --- 5. Query Chroma ---
    results = collection.query(
        query_embeddings=query_embeddings,
        include=include,
        n_results=top_k,
    )

    return results

      
def naive_retrieval(queries, 
                    df, 
                    collection_name, 
                    top_k=10, 
                    chunking_method=overlapping_chunking, 
                    metadata_in_text=True, 
                    emb_function="intfloat/e5-large-v2", 
                    hf_token=None, 
                    config= 
                    {"hnsw": 
                        {"space": "cosine", 
                         "ef_construction": 200,
                         "ef_search": 200, 
                         "max_neighbors": 
                             32}
                    },
                    embed_idiap=False, 
                    overwrite=False, 
                    query_rewriting=False, 
                    gpu_token=None):
    """This function retrieves the top-k most relevant document chunks for one or more queries
    using a simple retrieval pipeline without metadata filtering.


    Parameters
    ----------
    queries : list[str] or pd.DataFrame
        Queries to retrieve documents for. For DataFrames, a column
        "Query" must be present.
    df : pd.DataFrame
        Original EMN Country Factsheets dataset.
    collection_name : str
        Name of the Chroma collection (e.g. 'emn_final').
    top_k : int
        Number of most relevant chunks to retrieve per query.
    chunking_method : callable
        Chunking method to use (e.g. overlapping_chunking).
    metadata_in_text : bool
        Set to True to include metadata inside the chunks.
    emb_function : str
        Name of the embedding model to use.
    hf_token : str
        Hugging Face token.
    config : dict
        Configuration dictionary for the Chroma vector store (e.g. HNSW parameters).
    embed_idiap : bool
        Set to True to use GPUStack deployed embedding model.
    overwrite : bool
        Set to True to overwrite existing Chroma collection.
    query_rewriting : bool
        Set to True to rewrite the user query before retrieval.           
    gpu_token : str
        GPUStack token.
   

    Returns
    -------
    results : dict
        Retrieval results returned by Chroma. Each key maps to a list of length
        n_queries, where each element is a list of the top-k retrieved items for
        that query. Typically includes "documents", "metadatas", and "distances".
    """
    # Add word and token counts
    df = add_counts(df)
    
    # In case we decide to put metadata inside the text
    if metadata_in_text:
        # Add combined column
        if "Combined" in df.columns:
          df = df.drop(columns=["Combined"])
    
        df['Combined'] = df.drop(columns=['grouped_title_section']).astype(str).agg(' '.join, axis=1)
        # Generate chunks and metadata
        chunks, metadatas = chunk_combined_df(chunking_method, df)   
    else:
        # Generate chunks and metadata
        chunks, metadatas = chunk_df(chunking_method, df)
    
    # Generate collection given specified embedding function
    # If collection already exists, get collection
   
    collection = generate_embeddings(chunks=chunks, metadatas=metadatas, base_name=collection_name, emb_model=emb_function, hf_token=hf_token, config=config, overwrite=overwrite, gpu_token=gpu_token)
    # Retrieve top k chunks
    queries_rewritten = []
    if query_rewriting:
        for i in range(len(queries)):
            user_query = queries['Query'].loc[i]
            query_rewritten = rewrite_query(user_query, token=gpu_token)
            queries_rewritten.append(query_rewritten) 
        
        results = retrieve(queries_df=queries_rewritten, collection=collection, emb_model=emb_function, hf_token=hf_token, top_k=top_k,embed_idiap=embed_idiap, gpu_token=gpu_token)
    else:
        results = retrieve(queries_df=queries, collection=collection, emb_model=emb_function, hf_token=hf_token, top_k=top_k,embed_idiap=embed_idiap, gpu_token=gpu_token)
    return results
