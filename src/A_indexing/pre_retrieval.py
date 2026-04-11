#import nltk
#from nltk.tokenize import sent_tokenize
#nltk.download('punkt_tab')
from math import floor
from IPython.display import display
import numpy as np


def add_counts(df):
    """This function adds word and token counts columns to a pandas dataframe.
    
    The token count is an approximated as 320 words ~ 512 tokens.
    
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame, should have a 'content' column.
   
    Returns
    -------
    pd.DataFrame
        Transformed DataFrame with two new columns: 'Word_Count' and 'Token_Count'
    """
    word_count_total = [len(x.split()) for x in df['content'].tolist()]
    df['Word_count'] = word_count_total
    df['Token_count'] = np.array(word_count_total)*512/320
    
    return df

def overlapping_chunking(text, token_size=512, overlap_ratio=0.15):
    """This function performs overlapping chunking.
    
    The token count is approximated as 320 words ~ 512 tokens.
    
    
    Parameters
    ----------
    text : str
        Text that might need to be chunked.
    token_size : int
        Maximum number of tokens allowed per chunk.
    overlap_ratio : float
        Ratio of overlap two chunks originated from the same text should have.
        E.g.
        For a 0.15 overlap ratio, if 'text' is chunked into 'text1' and 'text2' (meaning # tokens in text>token_size), 
        then text1 is chunk_size long, and the last 15% of the text1 are the beginning of text2.
   
    Returns
    -------
    chunks : list[str]
        List of chunks.
    """
    chunk_size = floor(token_size*320/512)
    overlap = floor(overlap_ratio*chunk_size)
    words = text.split()
    chunks = []
    start = 0
    
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap
        
    return chunks
        

def chunk_df(chunking_method, df, max_token_per_chunk=512, overlap_ratio=0.15):
    """This function splits each row's text content into chunks (optionally), and returns chunks and metadata for each chunk.
    
    The token count is approximated as 320 words ~ 512 tokens.
    
    
    Parameters
    ----------
    chunking_method : callable, or None
        The chunking method to use (in the final version, only overlapping_chunking works, but other methods could be added).
    df : pd.DataFrame
        DataFrame with columns 'country', 'year', 'section', 'subsection', 'content'
        Note: if chunking_method is not none, then an additional 'Token_count' column should be present in df.
    max_token_per_chunk : int
        Maximum number of tokens allowed per chunk.
    overlap_ratio : float
        Ratio of overlap two chunks originated from the same text should have.
        E.g.
        For a 0.15 overlap ratio, if 'text' is chunked into 'text1' and 'text2' (meaning # tokens in text>token_size), 
        then text1 is chunk_size long, and the last 15% of the text1 are the beginning of text2.
   
    Returns
    -------
    chunks : list[str]
        List of chunks.
    metadatas : list[dict]
        List of dictionaries of the metadata of all chunks.
        I.e. ID (in the original df), Country, Year, Section, Subsection, Chunk_index.
        E.g., if text is chunked into text1 and text2, both chunks have the same metadata ID (corresponding to the row
        ID of text in df), but text1 has Chunk_index=0 and text2 has Chunk_index=1.
    """
    chunks = []
    metadatas = []
    for index, data in df.iterrows():
        id = index
        country = data['country']
        year = data['year']
        title = data['section']
        subtitle = data['subsection']
        # no chunking
        if chunking_method is None:
            chunks.append(data['content'])
            metadatas.append({
                "ID": int(index),
                "Country": country,
                "Year": int(year),
                "Section": title,
                "Subsection": subtitle,
                "Chunk_index": 0
            })
            continue  # skip to next row

        # chunking
        if data['Token_count'] <= max_token_per_chunk:
            chunks.append(data['content'])
            metadatas.append({
                "ID": int(index),
                "Country": country,
                "Year": int(year),
                "Section": title,
                "Subsection": subtitle,
                "Chunk_index": 0
            })
        else:
            cell_chunks = chunking_method(data['content'], max_token_per_chunk, overlap_ratio)
            for j, chunk in enumerate(cell_chunks):
                chunks.append(chunk)
                metadatas.append({
                    "ID": int(index),
                    "Country": country,
                    "Year": int(year),
                    "Section": title,
                    "Subsection": subtitle,
                    "Chunk_index": j
                })
        
    return chunks, metadatas


def chunk_combined_df(chunking_method, df, max_token_per_chunk=512, overlap_ratio=0.15):
    """This function first combines all columns into a single column:
            country | year | section | subsection | content | grouped_title_section | Combined
            <A>     | <B>  | <C>     |   <D>      | <E>     |         <F>           | < A B C D E>
    
    It then computes the number of tokens per text cell and generates chunks for cells over the token limit.
    The metadata is readded at the beggining of each chunk (except the first one, which already contains it).
    
    So we'll have
            chunk 1: <A B C D E1>
            chunk 2: <A B C D E2>
            ...
    
    Parameters
    ----------
    chunking_method : callable, or None
        The chunking method to use (in the final version, only overlapping_chunking works, but other methods could be added).
    df : pd.DataFrame
        DataFrame with columns 'country', 'year', 'section', 'subsection', 'content'
        Note: if chunking_method is not none, then an additional 'Token_count' column should be present in df.
    max_token_per_chunk : int
        Maximum number of tokens allowed per chunk.
    overlap_ratio : float
        Ratio of overlap two chunks originated from the same text should have.
        E.g.
        For a 0.15 overlap ratio, if 'text' is chunked into 'text1' and 'text2' (meaning # tokens in text>token_size), 
        then text1 is chunk_size long, and the last 15% of the text1 are the beginning of text2.
   
    Returns
    -------
    chunks : list[str]
        List of chunks.
    metadatas : list[dict]
        List of dictionaries of the metadata of all chunks.
        I.e. ID, Country, Year, Section, Subsection, Chunk_index, Raw_text
    """
    chunks = []
    metadatas = []
    for index, data in df.iterrows():
        id = index
        country = data['country']
        year = data['year']
        title = data['section']
        subtitle = data['subsection']
        metadata_text = f"{country} {year} {title} {subtitle} "
        base_metadata = {
            "ID": int(index),
            "Country": country,
            "Year": int(year),
            "Section": title,
            "Subsection": subtitle
        }
        # no chunking
        if chunking_method is None:
            chunks.append(data['Combined'])
            metadatas.append({
                "ID": int(index),
                "Country": country,
                "Year": int(year),
                "Section": title,
                "Subsection": subtitle,
                "Chunk_index": 0,
                "Raw_text": data['content'] 
            })
            continue  # skip to next row

        # chunking
        if data['Token_count'] <= max_token_per_chunk:
            chunks.append(data['Combined'])
            metadatas.append({
                **base_metadata,
                "Chunk_index": 0,
                "Raw_text": data['content']
            })
        else:
            cell_chunks = chunking_method(data['content'], max_token_per_chunk-60, overlap_ratio) # remove 60 tokens to leave space for metadata text
            for j, chunk in enumerate(cell_chunks):
                if j==0:
                    metadata_chunk = chunk
                elif j>0:
                    metadata_chunk = metadata_text + chunk
                chunks.append(metadata_chunk)
                metadatas.append({
                    **base_metadata,
                    "Chunk_index": j,
                    "Raw_text": chunk
                })
        
    return chunks, metadatas
