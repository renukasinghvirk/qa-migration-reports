from src.E_common.augmentations import rank_context

def build_prompt(results, 
                 user_question, 
                 version="v8", 
                 verbose=False, 
                 filter_context=False, 
                 ranking_model_name='llama3.1', 
                 token=None):
    """This function builds the prompt that will be given to the generation model.
        
    
    Parameters
    ----------
    results : dict
        Retrieval results returned by Chroma. Each key maps to a list of length
        n_queries, where each element is a list of the top-k retrieved items for
        that query. 
    user_question : str
        The user query.
    version : str
        Prompt version to use, see prompts below.
    verbose : bool
        Set to True for debugging.
    filter_context : bool
        Set to True to apply context filtering step.
    ranking_model_name : str
        If filter_context=True, name of the LLM to use for ranking step.
    token : str or None
        GPUStack token, must be provided if filter_context=True.
        
    Returns
    -------
    generation_prompt : str
        Prompt to give the generation LLM.
    context_str : str
        The context provided to the generation LLM.
        E.g.
        Metadata: 
        Country: Finland, Year: 2012, Section: IRREGULAR MIGRATION, Subsection: Main
        Text:
        This is some example text.
    """
    # --- Unpack the single-query results ---
    k = len(results['metadatas'][0])
        
    context = []
    for i in range(k):
        # raw text
        text = results['metadatas'][0][i]['Raw_text']

        # metadata
        year = results['metadatas'][0][i]['Year']
        country = results['metadatas'][0][i]['Country']
        section = results['metadatas'][0][i]['Section']
        subsection = results['metadatas'][0][i]['Subsection']
        metadata_text = f"Country: {country}, Year: {year}, Section: {section}, Subsection: {subsection} \n"
        single_context = {"Metadata": metadata_text, "Text": text}
        
        # --- Select only relevant context chunks ---
        if filter_context:
            context_score = rank_context(user_question, single_context, verbose=verbose, model_name=ranking_model_name, token=token)
            if context_score >= 3:
                context.append(single_context)
        else:
            context.append(single_context)
        
    # --- Instruction section ---
    if version == "v1":
        instruction = (
            "Provide only the final answer in one sentence."
        )
    elif version == "v2":
        instruction = (
            # attempt 1:
            #"[0] do not output steps [0],[1],[2],[3],[4],[5]"
            # "[1] identify if any metadata (year, country) is mentioned in the query. "
            # "[2] if so, check if any context matches the metadata, and use it to answer."
            # "[3] if not, say you don't know. "
            # "[4] read the question again and verify your answer. "
            # "[5] if you did not answer the question, restart at [0]"
            # "[6] if you repeat the same sentence over, only output the final answer."
            # "[7] only output the final answer in one sentence. "
            # attempt 2:
            # "Identify if a year or country is mentioned in the question."
            # "If both of these are mentioned, check if some context matches both the country and the year."
            # "If so, see if the text is sufficient to answer the question and either use it to answer or say you don't know."
            # "If either the year or country mentioned, check if some context matches."
            # "If so, see if the text is sufficient to answer the question and either use it to answer or say you don't know."
            # "If neither year nor country is mentioned, try to answer anyway."
            # "Say if you don't know."
            # "Provide only the final answer and its metadata (country, year, title, subtitle) in one sentence."
            # attempt 3:
            # "[0] Identify if a year or country is mentioned in the question."
            # "[1] If both of these are mentioned, check if some context matches both the country and the year."
            # "[2] If so, see if the text is sufficient to answer the question and either use it to answer or say you don't know."
            # "[3] If either the year or country mentioned, check if some context matches."
            # "[4] If so, see if the text is sufficient to answer the question and either use it to answer or say you don't know."
            # "[5] If neither year nor country is mentioned, try to answer anyway."
            # "[6] Say if you don't know."
            # "[7] Provide only the final answer and its metadata (country, year, title, subtitle) in one sentence."
            # attempt 4:
            # "Don't use the context whose country or year doesn't match the one specified in the question."
            # "Provide only the final answer and its metadata (country, year, title, subtitle) in one sentence."
            # attempt 5:
            "Focus on the first text first."
            "If you can, provide only the final answer and its source (country, year, category) in one sentence."
            "Otherwise, use all the text."
        )
        
    elif version == "v3":
        instruction = (
            "Provide only the final answer and its source (country, year, category) in one sentence."
        )
    
    elif version == "v4":
        instruction = (
            "Provide only the final answer and its metadata (country, year, section, subsection) in one sentence."
        )
        
    elif version == "v5":  
        instruction = (
            "Provide only the final answer and its metadata (country, year, section, subsection) in one sentence. Double check your answer."
        )  
        
    elif version == "v6":  
        instruction = (
            "Provide only the final answer and its metadata (country, year, section, subsection) in one sentence. Put the metadata on the next line as 'Metadata:'."
        )  

    elif version == "v7":
        context_str = "\n".join([f"Metadata:\n {c['Metadata']} Text: \n{c['Text']}" for c in context])
        
        generation_prompt = (
        "You are an AI assistant. Below is a user question "
        "followed by some contextual documents. "
        "Use the context, if relevant, to answer the question. "
        "If something is not in the context, say you don't know. "
        "Provide only the answer; "
        "do not repeat the question or list the documents.\n\n"
        f"Question: {user_question}\n"
        "Context:\n"
        f"{context_str}\n"
        "Answer:"
        )
    
        return generation_prompt, context_str
    
    elif version == "v8":
        instruction = (
            "Provide only the final answer in one sentence."
        )
        
    else:
      raise ValueError(f"Unknown version: {version}")
  
    context_str = "\n".join([f"Metadata:\n {c['Metadata']} Text: \n{c['Text']}" for c in context])

    # --- Final generation prompt  ---
    generation_prompt = (
        "You are a helpful assistant that answers questions based on context.\n\n"
        f"Question:\n{user_question}\n\n"
        f"Context:\n{context_str}\n\n"
        f"### Instruction:\n{instruction}\n\n"
        "### Answer:\n"
    )

    return generation_prompt, context_str


