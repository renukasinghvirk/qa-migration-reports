import openai

def rewrite_query(user_question: str,
    model_name: str = 'llama3.1',
    max_new_tokens: int = 200,
    temperature: float = 0.0,
    top_p: float = 1.0,
    token: str = None,
    verbose: bool = False):
    """This function takes a query as input and returns a rewritten, more complete version.

    Parameters
    ----------
    model_name : str
        Name of the large language model to use
        to rewrite the query (must have been deployed on GPUSTACK).
    max_new_tokens : int
        The maximum number of new tokens the model can generate.
    temperature : float
        Sampling temperature to use, 0.0 making the output more 
        deterministic while larger values make it more random.
    top_p : float
        As described by OpenAI:
        Nucleus sampling, where the model considers the results of the 
        tokens with top_p probability mass. So 0.1 means only the tokens 
        comprising the top 10% probability mass are considered.
        Recommended to either change temperature (default 1.0)
        or top_p (default 1.0), not both.
    token: str
        GPUStack token.
    verbose: bool
        Set to true for debugging.    


    Returns
    -------
    str
        The rewritten query.

    References
    ----------
    .. [1] OpenAI https://platform.openai.com/docs/api-reference/chat   
    """
    client = openai.OpenAI(
    api_key=token,  # INSERT YOUR GPUSTACK TOKEN HERE
    base_url="http://localhost:8888/v1" # Use /v1 as an alias
    )
   
    prompt = ("You are tasked with rewriting the following user question to create the most effective "
            "search query for retrieving relevant section from the European Migration Network country factsheets."
            "These sections focus on a wide array of topics.\n\n"
            "Please transform the user question into an extended query string that includes the essential "
            "keywords , expansions , or synonymous phrases that might appear in the text sections of the European Migration Network country factsheets, "
            "while staying faithful to the user's intent.\n\n"
            "The output should remain in the form of a question (end with a question mark). \n\n"
            f"User question: {user_question}\n\n"
            "Output only a refined query string (no extra commentary)."
            )
    completion = client.chat.completions.create(
    model=model_name,
    messages=[
        {"role": "developer", "content": "You are an expert on European Migration."},
        {
            "role": "user",
            "content": prompt,
        },
    ],
    temperature=temperature,
    max_tokens=max_new_tokens,
    top_p=top_p
    )
    
    rewritten_question = completion.choices[0].message.content

    if verbose:
        print(f"Original Question: {user_question}")
        print(f"Rewritten Question: {rewritten_question}")
      
    # remove gpt-oss message
    if rewritten_question is None:
        rewritten_question = user_question
        
    elif rewritten_question != None and rewritten_question.startswith("<|channel|>final<|message|>"):
        rewritten_question = rewritten_question[len("<|channel|>final<|message|>"):]
    else:
        return rewritten_question
    return rewritten_question


def rank_context(user_question: str,
                chunk: dict,
                model_name: str= 'llama3.1',
                max_new_tokens: int = 200,
                temperature: float = 0.0,
                top_p: float = 1.0,
                token: str = None,
                verbose=False):
    """This function takes a query and chunk as input and returns an integer score from 1-5.

    The score describes the relevance of the chunk given the query; that is,
    how relevant is this chunk as context to answer the query.
    
    Parameters
    ----------
    user_question : str
        The query/user question.
    chunk : dict
        The chunk to rate.
        E.g.
        chunk = {"Metadata": metadata_text, "Text": text}
        where 
        metadata_text = f"Country: {country}, Year: {year}, Section: {section}, Subsection: {subsection} \n"   
    max_new_tokens : int
        The maximum number of new tokens the model can generate.    
    temperature : float
        Sampling temperature to use, 0.0 making the output more 
        deterministic while larger values make it more random.
    top_p : float
        As described by OpenAI:
        Nucleus sampling, where the model considers the results of the 
        tokens with top_p probability mass. So 0.1 means only the tokens 
        comprising the top 10% probability mass are considered.
        Recommended to either change temperature (default 1.0)
        or top_p (default 1.0), not both.
    token: str
        GPUStack token.
    verbose: bool
        Set to true for debugging.    


    Returns
    -------
    int
        The relevance score of the chunk.
        
    Note
    ----
    If the model doesn't output a single integer, a default 5 is returned,
    so as to not keep the chunk in the context.

    References
    ----------
    .. [1] OpenAI https://platform.openai.com/docs/api-reference/chat   
    """
    client = openai.OpenAI(
    api_key=token,  # INSERT YOUR IDIAP TOKEN HERE
    base_url="http://localhost:8888/v1" # Use /v1 as an alias
    )
   
    prompt = ("Given the following user question and document, rate the document's relevance "
        "to the question on a scale from 1 (not relevant) to 5 (highly relevant). "
        "Output ONLY the number (1-5).\n\n"
        f"Question: {user_question}\n"
        f"Document:\n{chunk}\n"
        "\n###\nOnly respond with ONE of these tokens: 1 2 3 4 5\n"
        "###"
        )
    completion = client.chat.completions.create(
    model=model_name,
    messages=[
        {"role": "developer", "content": "You are an expert on European Migration."},
        {
            "role": "user",
            "content": prompt,
        },
    ],
    temperature=temperature,
    max_tokens=max_new_tokens,
    top_p=top_p
    )
    
    score = completion.choices[0].message.content

    if verbose:
        print(f"Chunk: {chunk}")
        print(f"Relevance score: {score}")
      
    try:
        return int(score.strip())
    except ValueError:
        return 5


def rewrite_queries(queries, token):
    """This function takes one or multiple queries as input and returns a dataframe of rewritten queries.

    Parameters
    ----------
    queries : pd.DataFrame
        DataFrame containing user queries. Must contain a column named "Query"
        with one query per row.
    token: str
        GPUStack token.
    
    Returns
    -------
    pd.DataFrame
        The transformed dataframe with rewritten queries.
    """
    queries_rewritten_df = queries.copy()
    for i in range(len(queries)):
        user_query = queries.loc[i, 'Query']
        query_rewritten = rewrite_query(user_question=user_query, token=token)
        queries_rewritten_df.loc[i, 'Query'] = query_rewritten
    return queries_rewritten_df