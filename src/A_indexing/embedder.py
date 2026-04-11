# src/embedder.py
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
import openai 

def load_embedder(model_name: str = 'intfloat/e5-large-v2', 
                  hf_token: str = None, 
                  embed_idiap= False, 
                  verbose=False, 
                  token: str = None):
    """This function creates and returns an embedding function given the following parameters:

    Parameters
    ----------
    model_name : str
        Name of the embedding model to use.
    hf_token: str
        Hugging face token.
    embed_idiap: bool
        Set to True if GPUStack embedding models should be used.
    verbose: bool
        Set to True for debugging.
    token: str
        GPUStack token.
    
    Returns
    -------
    Callable[[list[str]], np.ndarray]
        The function 'embed_texts(texts)' which returns an array of the vector 
        embeddings of shape (n_texts, dim) with dtype float32.
        
    Note
    ----
    1) If embed_idiap=True: the embeddings are generated via a GPUStack deployed model.
    2) Else, try to use SentenceTransformers for the embeddings.
    3) If all the above fail, fallback to HuggingFace embedding models.
    """
    if embed_idiap:
        def embed_texts(texts):
            client = openai.OpenAI(
                api_key=token, # INSERT YOUR GPUSTACK TOKEN HERE
                base_url="http://localhost:8888/v1"
            )
            response = client.embeddings.create(
                model=model_name,
                input=texts,
            )
            embs = [d.embedding for d in response.data]
            embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
            return np.asarray(embs, dtype=np.float32)
        return embed_texts

    else:
        try:
            model = SentenceTransformer(model_name)
            if verbose:
                print(f"[embedder] Loaded SentenceTransformer: {model_name}")

            def embed_texts(texts):
                embs = model.encode(
                    texts,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=verbose,
                    batch_size=32
                )
                return np.asarray(embs, dtype=np.float32)
            return embed_texts

        except Exception as e:
            if verbose:
                print(f"[embedder] SentenceTransformer load failed ({e}). Falling back to HF model.")

            tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
            model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                device_map="auto",
                token=hf_token
            )
            model.eval()

            def embed_texts(texts, batch_size=16):
                all_embs = []
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    inputs = tokenizer(
                        batch, return_tensors="pt", padding=True, truncation=True, max_length=512
                    ).to(model.device)
                    with torch.no_grad():
                        outputs = model(**inputs)
                        attn_mask = inputs["attention_mask"].unsqueeze(-1)
                        masked_sum = (outputs.last_hidden_state * attn_mask).sum(dim=1)
                        lengths = attn_mask.sum(dim=1)
                        embs = masked_sum / lengths
                        embs = torch.nn.functional.normalize(embs, p=2, dim=1)
                        all_embs.append(embs.cpu())
                    torch.cuda.empty_cache()
                return torch.cat(all_embs, dim=0).numpy().astype(np.float32)

            return embed_texts
