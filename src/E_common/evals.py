import ast
import numpy as np
import pandas as pd
import openai
import re
from src.A_indexing.embedder import *
# -------------------------------
# Metric helper functions
# -------------------------------

def precision_at_k(ids, answers, k):
    """This function computes and returns the precision@k of a given query.
    
    Parameters
    ----------
    ids : list[int]
        Ranked list of retrieved item ids, from most to least relevant.
    answers: list[int]
        List of answer row ids
    k: int
        Value of k for the precision@k.
    
    Returns
    -------
    Float
        The precision@k
    """
    if k == 0:
        return 0.0
    retrieved_k = ids[:k]
    hits = sum(a in retrieved_k for a in answers)
    return hits / k


def recall_at_k(ids, answers, k):
    """This function computes and returns the recall@k of a given query.
    
    Parameters
    ----------
    ids : list[int]
        Ranked list of retrieved item ids, from most to least relevant.
    answers: list[int]
        List of answer row ids
    k: int
        Value of k for the precision@k.
    
    Returns
    -------
    Float
        The recall@k
    """
    if len(answers) == 0:
        return 0.0
    retrieved_k = ids[:k]
    hits = sum(a in retrieved_k for a in answers)
    return hits / len(answers)


def f1_at_k(ids, answers, k):
    """This function computes and returns the f1@k of a given query.
    
    Parameters
    ----------
    ids : list[int]
        Ranked list of retrieved item ids, from most to least relevant.
    answers: list[int]
        List of answer row ids
    k: int
        Value of k for the precision@k.
        
    Note
    ----
    This functions computes the precision and recall by calling the 
    precision_at_k and recall_at_k functions defined above.
    
    Returns
    -------
    Float
        The f1@k
    """
    precision = precision_at_k(ids, answers, k)
    recall = recall_at_k(ids, answers, k)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def reciprocal_rank(ids, answers):
    """This function computes and returns the reciprocal rank of a given query.
    
    Parameters
    ----------
    ids : list[int]
        Ranked list of retrieved item ids, from most to least relevant.
    answers: list[int]
        List of answer row ids
    
    Returns
    -------
    Float
        The reciprocal rank.
    """
    for rank, id_ in enumerate(ids, start=1):
        if id_ in answers:
            return 1.0 / rank
    return 0.0


def average_precision(ids, answers):
    """This function computes and returns the average precision of a given query.
    
    Parameters
    ----------
    ids : list[int]
        Ranked list of retrieved item ids, from most to least relevant.
    answers: list[int]
        List of answer row ids
 
    Returns
    -------
    Float
        The average precision.
    """
    hits, precisions = 0, []
    for rank, id_ in enumerate(ids, start=1):
        if id_ in answers:
            hits += 1
            precisions.append(hits / rank)
    if len(answers) == 0:
        return 0.0
    return np.mean(precisions) if precisions else 0.0


# ----------------------------------
# Main retrieval evaluation function
# ----------------------------------

def evaluate_retrieval(queries_df, 
                       results, 
                       ks=[1,2,3,4,5,6,7,8,9,10], 
                       verbose=False):
    """This function computes and returns the Precision@K, Recall@K, F1@K, MRR, and MAP across multiple queries.
    
    Parameters
    ----------
    queries_df : pd.DataFrame
        DataFrame containing a column 'Query' with queries, and a column 'Answer', with a string of a list of integer 
        corresponding to the answer row ids.
        E.g.
        Query,Answer
        "Which Finnish ministry coordinated the development of the Future of Migration 2020 Strategy?","[3213]"   
        "What actions were taken by France against human trafficking in 2022?","[301,313,314]"
    results : dict
        Retrieval results returned by Chroma. Each key maps to a list of length
        n_queries, where each element is a list of the top-k retrieved items for
        that query. 
    ks: list[int]
        Values of k for which to compute the precision@k, recall@k and f1@k.
    verbose: bool
        Set to True for debugging.
    
    Returns
    -------
    metrics : dict[str, float]
        Dictionary of mean metrics aggregated across all evaluated queries. Contains
        keys "Precision@k", "Recall@k", "F1@k" for each k in 'ks', as well as:
        - "MRR`: mean reciprocal rank across queries
        - "MAP": mean average precision across queries
    per_query_df : pd.DataFrame
        Per-query metrics table with one row per evaluated query. Includes:
        - "QueryID" (the row index 'i' from 'queries_df')
        - "Precision@k", "Recall@k", "F1@k" columns for each k in 'ks'
        - "RR"`` (reciprocal rank for that query)
        - "AP" (average precision for that query)

    Notes
    -----
    The function assumes that results["metadatas"] is aligned with queries_df
    row-by-row (i.e., query i corresponds to results["metadatas"][i]).
    Retrieved IDs are extracted as ids = [m["ID"] for m in metadatas].

    References
    ----------
    .. [1] To understand the 'results' structure better 
           https://docs.trychroma.com/docs/querying-collections/query-and-get
    """

    precision_scores = {k: [] for k in ks}
    recall_scores = {k: [] for k in ks}
    f1_scores = {k: [] for k in ks}
    rr_scores = []
    ap_scores = []
    per_query = []

    for i in range(len(queries_df)):
        # Parse answers
        answers = queries_df['Answer'].iloc[i]
        if isinstance(answers, str):
            answers = ast.literal_eval(answers)
        if not answers or all(a == -1 for a in answers):
            continue

        # Retrieved IDs
        metadatas = results['metadatas'][i]
        ids = [m['ID'] for m in metadatas]

        if verbose:
            print(f"\n🟩 Query {i}:")
            print(f"   ✅ Correct: {answers}")
            print(f"   📄 Retrieved: {ids[:max(ks)]}")

        row = {"QueryID": i}

        # Per-K metrics
        for k in ks:
            prec = precision_at_k(ids, answers, k)
            rec = recall_at_k(ids, answers, k)
            f1  = f1_at_k(ids, answers, k)

            precision_scores[k].append(prec)
            recall_scores[k].append(rec)
            f1_scores[k].append(f1)

            # store per-query values
            row[f"Precision@{k}"] = prec
            row[f"Recall@{k}"] = rec
            row[f"F1@{k}"] = f1

            if verbose:
                print(f"   @K={k:<2d}: Prec={prec:.2f}, Rec={rec:.2f}, F1={f1:.2f}")

        # Rank-sensitive metrics
        rr = reciprocal_rank(ids, answers)
        ap = average_precision(ids, answers)
        rr_scores.append(rr)
        ap_scores.append(ap)
        row["RR"]  = rr
        row["AP"]  = ap

        per_query.append(row)

    # ---- Aggregate overall means ----
    metrics = {}
    for k in ks:
        metrics[f"Precision@{k}"] = np.mean(precision_scores[k]) if precision_scores[k] else 0.0
        metrics[f"Recall@{k}"]    = np.mean(recall_scores[k])    if recall_scores[k]    else 0.0
        metrics[f"F1@{k}"]        = np.mean(f1_scores[k])        if f1_scores[k]        else 0.0

    metrics["MRR"] = np.mean(rr_scores) if rr_scores else 0.0
    metrics["MAP"] = np.mean(ap_scores) if ap_scores else 0.0

    # ---- Summary printout ----
    print("\n=== 🔎 Summary across all queries ===")
    for k in ks:
        print(f"@{k:<2d}: Prec={metrics[f'Precision@{k}']:.3f} | "
              f"Rec={metrics[f'Recall@{k}']:.3f} | "
              f"F1={metrics[f'F1@{k}']:.3f}")
    print(f"\nMRR={metrics['MRR']:.3f} | MAP={metrics['MAP']:.3f}")

    # Convert per-query results to DataFrame
    per_query_df = pd.DataFrame(per_query)

    return metrics, per_query_df


# ------------------------------------
# Main generation evaluation functions
# ------------------------------------

def cosine_similarity(embedding1, embedding2):
    """This function computes and returns the cosine similarity between two vectors.
    
    Parameters
    ----------
    embedding1 : np.ndarray
        First vector.
    embedding2: np.ndarray
        Second vector to compare against (must have the same dimension as embedding1).
    
    Returns
    -------
    float 
        cosine similarity score
    """
    dot_product = np.dot(embedding1, embedding2)
    norm_a = np.linalg.norm(embedding1)
    norm_b = np.linalg.norm(embedding2)
    return dot_product / (norm_a * norm_b)


def clean_text(x):
    """This function takes text as input and returns a cleaned version.
    
    If any information about the metadata (whether given as 'Metadata:' or 'Country:' directly) 
    is present in the input text (x), it is removed.
    Line breaks are also removed.
 
    E.g.
        input:
        'The VIS was implemented in Iraq in 2012.
        Metadata: 
        Country: Poland, Year: 2012, Section: ..., Subsection: ...'

        output:
        'The VIS was implemented in Iraq in 2012.'
    
    Parameters
    ----------
    x : str
        Text to clean.
        
    Note
    ----
    This functions is useful when generated answers contain some metadata, while
    reference answers dont'. In order to not get lower cosine similarity scores due to the Metadata part, 
    it is removed.
    That way, 
    'The VIS was implemented in Iraq in 2012. Metadata: Country: Poland, Year: 2012, Section: ..., Subsection: ...'
    and
    'The VIS was implemented in Iraq in 2012.'
    get a cosine similarity score of 1.
    
    Returns
    -------
    str 
        Cleaned text.
    """
    x = re.sub('Metadata:', '', x)
    x = re.sub('\n', ' ', x)
    x = x.split('Country', 1)[0]
    return x.strip()

def answers_similarity(text_generated, text_manual, hf_token=None, gpu_token=None):
    """This function takes two sentences as input and returns their cosine similarity.
   
    The two sentences are first cleaned to ensure they have the same format (i.e., no metadata).
    They are then embedded using the same embedding model.
    Finally, their cosine similarity is computed and returned.
    
    Parameters
    ----------
    text_generated : str
        The text generated by an LLM (e.g. the model output).
    text_manual : str
        The manually written text (e.g. reference answer).
    hf_token : str
        The HuggingFace token, required if embeddings are made with HF model.
    gpu_token : str
        GPUStack token, required if embeddings are made with GPUStack deployed model.
        
    Note
    ----
    This functions works for any two sentences given as strings, but here these are specified as 'generated' and 
    'manual' because it is the intented use.
    
    
    Returns
    -------
    float 
        Cosine similarity.
    """
    embed = load_embedder(hf_token=hf_token, token=gpu_token)

    text_generated_clean = clean_text(text_generated)
    text_manual_clean    = clean_text(text_manual)
    
    embedding_generated = embed(text_generated_clean)
    embedding_manual    = embed(text_manual_clean)
    
    return cosine_similarity(embedding_generated, embedding_manual)


# ----------------------------------- Bootstrap -----------------------------------
def bootstrap_mean_ci(values, B=10000, ci=95, random_state=None):
    """This function estimates the mean and a confidence interval using bootstrap resampling.
    
    Parameters
    ----------
    values : np.ndarray
        1D array of metric values (e.g. cosine similarity scores).
    B : int
        Number of bootstrap resamples to draw (i.e., how many times to simulate the experiment).
    ci : int
        Confidence interval. 
        E.g. 95 for a 95% confidence interval.
    random_state : int
        A seed to initialize the BitGenerator. If None, then fresh, unpredictable entropy 
        will be pulled from the OS.  
        
    Returns
    -------
    values.mean() : float
        Mean of the input values.
    (lower, upper) : tuple[float, float]
        Lower and upper bounds of the bootstrap confidence interval.
 
    References
    ----------
    .. [1] Random generator seed https://numpy.org/doc/2.2/reference/random/generator.html   
    """
    rng = np.random.default_rng(random_state)
    values = np.asarray(values)
    n = len(values)

    means = np.empty(B)
    for b in range(B):
        # choose n values with replacement (fake dataset)
        sample = rng.choice(values, size=n, replace=True)
        
        # compute the mean
        means[b] = sample.mean()

    # compute 2.5 and 97.5th percentile (95% interval)
    alpha = (100 - ci) / 2
    lower, upper = np.percentile(means, [alpha, 100 - alpha])
    return values.mean(), (lower, upper)


def bootstrap_diff_ci(values_a, values_b, B=10000, ci=95, random_state=None):
    """This function estimates the difference in means between two samples using bootstrap resampling.
   
    Parameters
    ----------
    values_a : np.ndarray
        1D array of metric values for model A.
    values_b : np.ndarray
        1D array of metric values for model B.
    B : int
        Number of bootstrap resamples to draw (i.e., how many times to simulate the experiment).
    ci : int
        Confidence interval. 
        E.g. 95 for a 95% confidence interval.
    random_state : int
        A seed to initialize the BitGenerator. If None, then fresh, unpredictable entropy 
        will be pulled from the OS.  

    Returns
    -------
    diff_mean : float
        Observed difference in sample means (mean(values_a) - mean(values_b)).
    ci_bounds : tuple[float, float]
        Lower and upper bounds of the bootstrap confidence interval for the
        difference in means.
    p_value : float
        Bootstrap p-value for the null hypothesis that the true
        difference in means is zero.


    References
    ----------
    .. [1] Random generator seed https://numpy.org/doc/2.2/reference/random/generator.html   
    """
    rng = np.random.default_rng(random_state)
    values_a = np.asarray(values_a)
    values_b = np.asarray(values_b)
    n_a, n_b = len(values_a), len(values_b)

    diffs = np.empty(B)
    for b in range(B):
        # sample with replacement
        sample_a = rng.choice(values_a, size=n_a, replace=True)
        sample_b = rng.choice(values_b, size=n_b, replace=True)
        diffs[b] = sample_a.mean() - sample_b.mean()

    # do the same as function bootstrap_mean_ci but for the difference between two models
    alpha = (100 - ci) / 2
    lower, upper = np.percentile(diffs, [alpha, 100 - alpha])

    obs_diff = values_a.mean() - values_b.mean()
    p_val = 2 * min(
        (diffs >= 0).mean(),
        (diffs <= 0).mean()
    )

    return obs_diff, (lower, upper), p_val

# ---------------
# Unused function
# ---------------

def jaccard_similarity(text_generated, text_manual):
    """This function computes the Jaccard similarity between two text strings.

    Parameters
    ----------
    text_generated : str
        Generated text (e.g. model output).
    text_manual : str
        Reference text to compare against.

    Returns
    -------
    float
        Jaccard similarity score in the range [0, 1], where 1.0 indicates
        identical word sets and 0.0 indicates no shared words.
    """
    # remove metadata if present
    text_generated_clean = clean_text(text_generated)
    text_manual_clean    = clean_text(text_manual)
    
    # remove any punctuation
    text_generated_clean = re.sub(r"[,.!?]", "", text_generated_clean)
    text_manual_clean = re.sub(r"[,.!?]", "", text_manual_clean)
    
    # split sentences into list of words
    text_generated_set = set(text_generated_clean.split())
    text_manual_set = set(text_manual_clean.split())

    intersection = len(text_generated_set.intersection(text_manual_set))
    union = len(text_generated_set.union(text_manual_set))
    return intersection/union


