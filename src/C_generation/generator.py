import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import openai
from src.E_common.evals import clean_text

def generate_answer_from_prompt_openai(
    prompt: str,
    model_name: str,
    max_new_tokens: int = 200,
    temperature: float = 0.0,
    top_p: float = 1.0,
    gpu_token: str = None):
    """This function generates text from a prompt using a GPUStack deployed model.

    Parameters
    ----------
    prompt : str
        The prompt to give the model.
    model_name: str
        Name of the GPUStack deployed model to use.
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
    gpu_token: str
        GPUStack token.
    
    Returns
    -------
    str
        The model output.

    References
    ----------
    .. [1] OpenAI https://platform.openai.com/docs/api-reference/chat  
    """
    client = openai.OpenAI(
    api_key=gpu_token,  # INSERT YOUR GPUSTACK TOKEN
    base_url="http://localhost:8888/v1" # Use /v1 as an alias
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
    
    answer = completion.choices[0].message.content 

    # remove gpt-oss message
    if answer is None:
        answer = "I couldn't find an answer." 
        
    elif answer != None and answer.startswith("<|channel|>final<|message|>"):
        answer = answer[len("<|channel|>final<|message|>"):]
    else:
        return answer
    return answer

# ---------------------------------------------------
# The function below is not used in the final version
# ---------------------------------------------------
def generate_answer_from_prompt(
    prompt: str,
    model_name: str,
    *,
    hf_token: str | None = None,
    preloaded_model=None,
    preloaded_tokenizer=None,
    max_length: int = 2048,
    max_new_tokens: int = 800,
    temperature: float = 0.0,
    do_sample: bool = False,
    seed: int = 42
) -> str:
    """This function generates text from a prompt using a Hugging Face model.
    
    Rather than using GPUStack deployed models, this function works with Hugging Face.

    Parameters
    ----------
    prompt : str
        The prompt to give the model.
    model_name: str
        Name of the Hugging Face model to use.
    hf_token: str
        Hugging Face token.
    preloaded_model: transformers.PreTrainedModel
        Preloaded Hugging Face model.
    preloaded_tokenizer: transformers.PreTrainedTokenizerBase
        Preloaded tokenizer.
    max_length: int
        Maximum number of tokens for the input prompt.
    max_new_tokens : int
        The maximum number of new tokens the model can generate.
    temperature : float
        Sampling temperature to use, 0.0 making the output more 
        deterministic while larger values make it more random.
    do_sample: bool
        Set to True to sample tokens during generation. 
        Set to False for deterministic generation.
    seed: int
        Only impacts when do_sample=True.  
    
    Returns
    -------
    str
        The model output.
    """

    # --- Token setup ---
    if hf_token:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    # --- Model loading (reuse if provided) ---
    tokenizer = preloaded_tokenizer or AutoTokenizer.from_pretrained(model_name, token=hf_token)
    model = preloaded_model or AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        token=hf_token
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Tokenize prompt ---
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)

    # --- Generation config ---
    gen_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
        top_p=1.0,
        #store=False
        # either change top_p or temperature, not both
    )

    torch.manual_seed(seed)

    # --- Generate ---
    outputs = model.generate(
        **inputs,
        generation_config=gen_config,
        eos_token_id=tokenizer.eos_token_id,
    )

    # --- Decode only continuation ---
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    if answer.startswith("<|channel|>final<|message|>"):
        answer = answer[len("<|channel|>final<|message|>"):]

        
    return answer
