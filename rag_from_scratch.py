import os
import requests
import fitz
import pandas as pd
import numpy as np
import time
import torch
import re
from tqdm.auto import tqdm
from spacy.lang.en import English
from sentence_transformers import SentenceTransformer,util
from transformers import AutoTokenizer,AutoModelForCausalLM

device = 'cuda' if torch.cuda.is_available() else 'cpu'

pdf_path = 'dissertation.pdf'
url ='https://raw.githubusercontent.com/SarathKumarKomathukattil/deep-learning-perception-system/main/docs/dissertation.pdf'
if not os.path.exists(pdf_path):
    print("File doesn't exist!, downloading.")
    response = requests.get(url)
    if response.status_code == 200:
        with open(pdf_path,'wb') as file:
            file.write(response.content)
        print(f'The file has been downloaded and save as {pdf_path}')
    else:
        print(f"Failed to download the file: {response.status_code}")
else:
    print("File exists")

def text_formatter(text:str):
    """Performs minor formatting on the text"""
    cleaned_text  = text.replace('\n',' ').strip()
    return cleaned_text

def open_and_read_pdf(pdf_path:str):
    doc = fitz.open(pdf_path)
    pages_and_text =[]
    for page_number,page in tqdm(enumerate(doc)):
        text = page.get_text()
        text = text_formatter(text)
        pages_and_text.append({
            'page_number': page_number -9,
            'page_char-count': len(text),
            'page_word_count': len(text.split(" ")),
            'page_sentence_count':len(text.split(".")),
            'page_token_count':len(text)/4, #1 token = 4chars
            'text':text
        })
    return pages_and_text
    
pages_and_text = open_and_read_pdf(pdf_path)

nlp = English()
nlp.add_pipe('sentencizer')
for item in pages_and_text:
    item['sentences'] = list(nlp(item['text']).sents)
    item['sentences'] = [str(sentence) for sentence in item["sentences"]]
    item['page_sentence_count_spacy'] = len(item['sentences'])


#Create a function to split list of texts in to chunk size
slice_size = 10
def split_list(input_list:list[str],slice_size:int):
    return [input_list[i:i+slice_size] for i in range(0,len(input_list),slice_size)]

for item in tqdm(pages_and_text):
    item['sentence_chunks'] = split_list(input_list=item["sentences"],slice_size=slice_size)
    item['num_chunks'] = len(item['sentence_chunks'])

pages_and_chunks = []
for item in tqdm(pages_and_text):
    for sentence_chunk in item['sentence_chunks']:
        chunk_dict = {}
        chunk_dict['page_number'] = item['page_number']
        joined_sentence_chunk = "".join(sentence_chunk).replace("  "," ").strip()
        joined_sentence_chunk = re.sub(r'\.([A-Z])', r'. \1', joined_sentence_chunk)
        chunk_dict['sentence_chunk'] = joined_sentence_chunk
        chunk_dict['chunk_char_count'] = len(joined_sentence_chunk)
        chunk_dict['chunk_word_count'] = len(joined_sentence_chunk.split(' '))
        chunk_dict['chunk_token_count'] = len(joined_sentence_chunk)/4

        pages_and_chunks.append(chunk_dict)

df = pd.DataFrame(pages_and_chunks)

min_token_length = 30
pages_and_chunks_over_min_token_len = df[df['chunk_token_count']> min_token_length].to_dict(orient='records')


embedding_model = SentenceTransformer(model_name_or_path='all-mpnet-base-v2',
                                      device=device)

if not os.path.exists('dissertation_embeddings.csv'):
    for item in tqdm(pages_and_chunks_over_min_token_len):
        item['embedding'] = embedding_model.encode(item['sentence_chunk'])
        
    text_chunks_and_embeddings_df = pd.DataFrame(pages_and_chunks_over_min_token_len)
    text_chunks_and_embeddings_df.to_csv('dissertation_embeddings.csv',index=False)

else:
    print("dissertation_embeddings.csv already exists")

text_chunks_and_embeddings_df = pd.read_csv('dissertation_embeddings.csv')
text_chunks_and_embeddings_df["embedding"] = text_chunks_and_embeddings_df["embedding"].apply(
    lambda x: np.fromstring(x.strip("[]"), sep=" ")
)
embeddings = torch.tensor(np.stack(text_chunks_and_embeddings_df['embedding'].tolist(),axis =0),
             dtype=torch.float32).to(device)
pages_and_chunks = text_chunks_and_embeddings_df.to_dict(orient='records')

def retrieve_relevant_resources(query:str,
                               embeddings:torch.tensor,
                               model:SentenceTransformer=embedding_model,
                               n_resources_to_return:int=5,
                               print_time:bool=True
                               ):
    query_embedding = model.encode(query,convert_to_tensor=True,device=device)
    start_time = time.time()
    dot_scores = util.dot_score(a=query_embedding,b=embeddings)[0]
    end_time = time.time()

    if print_time:
        print(f'[INFO] Time taken to get score on {len(embeddings)} embeddings: {end_time-start_time:.5f} seconds.')

    scores,indices = torch.topk(dot_scores,k=n_resources_to_return)
    return scores,indices


model_id = 'Qwen/Qwen2.5-0.5B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_id)
llm_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype = torch.float16,
    device_map = device,
    low_cpu_mem_usage = False
)

query  = 'What were the ENet segmentation mIoU results for lane?'

sources,indices = retrieve_relevant_resources(query,embeddings,embedding_model)
print(f'Query: {query}')
context_items = [pages_and_chunks[i] for i in indices]
context = '\n-'.join([item['sentence_chunk']for item in context_items])
dialogue_template = [
    {"role": "system", "content": "You are a helpful assistant answering questions about a robotics dissertation. Answer using only the provided context. Quote specific numbers and metric names exactly as they appear. Do not invent terms or abbreviations."},
    {"role": "user", "content": f'Context: \n{context}\n\nQuery: {query}'}
]

prompt = tokenizer.apply_chat_template(conversation = dialogue_template,
                                       tokenize=False,
                                       add_generation_prompt=True)


input_ids = tokenizer(prompt,return_tensors = 'pt').to(device)
outputs = llm_model.generate(**input_ids,max_new_tokens=256)
generated_ids = [output_ids[len(inpt_ids):] for inpt_ids,output_ids in zip(input_ids['input_ids'],outputs)]
outputs_decoded = tokenizer.batch_decode(generated_ids,skip_special_tokens=True)[0]
print(f'RAG answer: \n\n{outputs_decoded}')

