from itertools import combinations_with_replacement
from src.E_common.evals import answers_similarity

def generate_answer_list(df, 
                         model_name: str, 
                         rater_name: str = "SCG1"):
    """This function extracts all the generated answers of a model.

    All generated model answers and reference answers are stored in the file generation_eval.csv.
    There is no file containing just the generated answers list, so this function allows to extract them.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the generated answers. Must have 'rater_name', 'llm', 'Query_ID' and 'llm_answer' columns.
    model_name: str
        Name of the GPUStack deployed model to use.
    rater_name : str
        Name of the rater to select questions from (all raters have the same questions, 
        so any name leads to the same queries)
    
    Returns
    -------
    list[str]
        List of answers (strings).
    """
    answers = (
    df.loc[
        (df["rater_name"] == rater_name) &
        (df["llm"] == model_name)
    ]
    .sort_values("Query_ID")   
    ["llm_answer"]           
    .tolist()
    )
    return answers

def compute_similarities_models(
    reference_answers,
    llm_answers,
    llm_names,
    access_token: str = None,
    gpu_token: str = None,
    verbose=True
    ):
    """This function extracts all the queries.

    Parameters
    ----------
    reference_answers : list[str] 
        List of reference answers.
    llm_answers: list[list[str]]
        List of the list of llm-generated answers for each model.
        I.e., the first element contains a list of all answers of model A, etc.
        E.g. [answers_model_A, answers_model_B, ...]
        where answers_model_X = [answer1, answer2, ...]
    llm_names : list[str]
        List of the different models in order of appearance.
        E.g. [model_A, model_B, ...]
    access_token: str
        Hugging Face token if embeddings should be generated using HF models.
    gpu_token: str
        GPUStack token if embeddings should be generated using GPUStack deployed models.
    verbose: bool
        Set to True for debugging. 

    Returns
    -------
    dict[str, list[float]]
        Similarity scores of all possible combinations
        E.g.
            {
                "reference__reference": [1.0, 1.0, 1.0],
                "reference__A": [0.91, 0.87, 0.89],
                "reference__B": [0.88, 0.84, 0.90],
                "A__A": [1.0, 1.0, 1.0],
                "A__B": [0.76, 0.81, 0.79],
                "B__B": [1.0, 1.0, 1.0],
            }
    """
    N = len(reference_answers)
    M = len(llm_names)

    assert all(len(ans) == N for ans in llm_answers), "All model lists must have the same length"
    assert len(llm_answers) == M, "llm_names and llm_answers sizes dont match"

    # generate names for all combinations pairs possible
    names = ["reference"] + llm_names
    pair_keys = list(combinations_with_replacement(names, 2))

    sims = {f"{a}__{b}": [] for a, b in pair_keys}

    for i in range(N):
        if verbose:
            print(f"---------------- {i+1}/{N} ----------------")

        answers = {"reference": reference_answers[i]}
        answers.update(
            {llm_names[m]: llm_answers[m][i] for m in range(M)}
        )

        for a, b in pair_keys:
            if a == b:
                sims[f"{a}__{b}"].append(1.0)
                continue

            s = answers_similarity(answers[a], answers[b], hf_token=access_token, gpu_token=gpu_token)
            sims[f"{a}__{b}"].append(s)

    return sims
