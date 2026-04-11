from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = Path(__file__).resolve().parents[2] / "data" / "chroma"
CHROMA_PATH.mkdir(parents=True, exist_ok=True)

def make_collection_name(base, emb_model, cfg):
    """This function generates a collection name based on the base name chosen,
       the embedding model used, and the configuration parameters used.
       
    This function allows to avoid using the same name for different embedding models 
    or configuration parameters, and makes it easier to track all the collections created.

    Parameters
    ----------
    base : str
        Base name of the collection, e.g. base="emn_nometadata_new".
    emb_model : str
        Name of the embedding model used, e.g. emb_model="intfloat/e5-small-v2"
    cfg : dict
        Configuration parameters, e.g.
        cfg = {
                "hnsw": {
                    "space": "cosine",         
                    "ef_construction": 200,    
                    "ef_search": 200,          
                    "max_neighbors": 32        
                }
            }

    Returns
    -------
    str
        The final collection name, e.g. emn_nometadata_new__intfloat_e5-small-v2__cosine_200_200_32.

    References
    ----------
    .. [1] ChromaDB configuration parameters https://docs.trychroma.com/docs/collections/configure   
    """
    emb_name = emb_model.replace("/", "_")
    cfg_part = f"{cfg['hnsw']['space']}_{cfg['hnsw']['ef_construction']}_{cfg['hnsw']['ef_search']}_{cfg['hnsw']['max_neighbors']}"
    return f"{base}__{emb_name}__{cfg_part}"

def get_collection(base, emb_model, cfg, verbose=False):
    """This function first generates the collection name given the input variables,
    and then either loads an existing persistent ChromaDB collection, or creates a new 
    persistent ChromaDB collection based on the previously generated name.
    
    Parameters
    ----------
    base : str
        Base name of the collection, e.g. base="emn_nometadata_new".
    emb_model : str
        Name of the embedding model used, e.g. emb_model="intfloat/e5-small-v2"
    cfg : dict
        Configuration parameters, e.g.
        cfg = {
                "hnsw": {
                    "space": "cosine",         
                    "ef_construction": 200,    
                    "ef_search": 200,          
                    "max_neighbors": 32        
                }
            }
    verbose: bool
        Set to True for debugging.

    Returns
    -------
    chromadb.api.models.Collection.Collection
        A persistent ChromaDB collection configured with the specified embedding
        model and indexing parameters.

    References
    ----------
    .. [1] ChromaDB collections https://cookbook.chromadb.dev/core/collections/#creating-a-collection
    """
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    name = make_collection_name(base, emb_model, cfg)
    try:
        col = client.get_collection(name, embedding_function=emb_model) # need to specify embedding model, otherwise dimensions mismatch when querying
        if verbose:
            print(f"Loaded collection '{name}'")
    except Exception:
        if verbose:
            print(f"Creating new collection '{name}'")
        emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=emb_model)
        col = client.create_collection(name=name, embedding_function=emb_fn, configuration=cfg)
    return col