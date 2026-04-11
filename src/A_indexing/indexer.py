# indexer.py
import numpy as np
import sys
sys.path.append("../..")
from src.A_indexing.build_chromadb import get_collection, CHROMA_PATH, make_collection_name
from sentence_transformers import SentenceTransformer
import chromadb
from src.A_indexing.embedder import *
import openai

def generate_embeddings(
    chunks, metadatas, base_name, emb_model,
    gpu_token=None,
    embed_idiap=False,
    overwrite=False,
    hf_token=None,
    config={"hnsw": {"space": "cosine", "ef_construction": 200, "ef_search": 200, "max_neighbors": 32}},
    verbose=False
):
    """This function builds or reuses a persistent ChromaDB collection and adds precomputed embeddings to it.
    
    
    Parameters
    ----------
    chunks : list[str]
        Text chunks to embed.
    metadatas : list[dict]
        Metadata for each chunk.
    base_name : str
        Base collection name (e.g. 'emn').
    emb_model : str
        Embedding model name (e.g. 'intfloat/e5-large-v2').
    gpu_token : str
        GPUStack token.
    embed_idiap : bool
        Set to True to use GPUStack deployed model for embeddings (and also deploy it on GPUStack!).
    overwrite : bool
        Set to True to delete existing collection before recreating it.
    hf_token : str
        Hugging Face token.
    config : dict
        Configuration parameters, e.g.
        config = {
                "hnsw": {
                    "space": "cosine",         
                    "ef_construction": 200,    
                    "ef_search": 200,          
                    "max_neighbors": 32        
                }
            }
    verbose : str
        Set to True for debugging.
        
    Returns
    -------
    ChromaDB collection.
    """
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    name = make_collection_name(base_name, emb_model, config)  

    # Create or reload collection
    if overwrite:
        try:
            client.delete_collection(name)
            if verbose:
                print(f"Deleted existing collection '{name}' (overwrite=True)")
        except Exception:
            pass

    try:
        collection = client.get_collection(name)
        if verbose:
            print(f"Loaded existing collection '{name}'")
    except Exception:
        collection = client.create_collection(name=name, configuration=config)
        if verbose:
            print(f"Created new collection '{name}'")

    # Skip if already filled
    if collection.count() > 0:
        if verbose:
            print(f"Collection '{name}' already has {collection.count()} entries. Skipping embedding.")
        return collection

    # === 1. Load embedding model ===
    if verbose:
        print(f"Loading embedding model: {emb_model}")
    embed = load_embedder(emb_model, hf_token=hf_token, embed_idiap=embed_idiap, verbose=verbose, token=gpu_token)

    # === 2. Compute embeddings ===
    embeddings = embed(chunks)
    embeddings = np.array(embeddings).tolist()

    # === 3. Add to Chroma ===
    ids = [str(i) for i in range(len(chunks))]
    batch_size = 1000
    for i in range(0, len(chunks), batch_size):
        collection.add(
            ids=ids[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            documents=chunks[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
        )
    if verbose:
        print(f"Indexed {len(chunks)} chunks into collection '{name}'")
    return collection
