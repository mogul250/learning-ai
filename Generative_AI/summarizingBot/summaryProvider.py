from transformers import AutoTokenizer,AutoModelForSeq2SeqLM,GenerationConfig
from datasets import load_dataset

library = load_dataset('knkarthick/dialogsum')
model_name = 'google/flan-t5-base'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
generation_config = GenerationConfig(max_new_token = 50,do_sample=True,top_k = 5,top_p = 0.8, temperature= 0.75)
# generation_config = GenerationConfig(max_new_token = 50)

# ----------------------------------------------Zero shot inference with prompt template from T5
    

# dashline = '_'.join('' for i in range(100))
# indices = [40,200]
# for i,index in enumerate(indices):
#     print(dashline)
#     print(f"EXAMPLE: {i+1}")
#     print(library['test'][index]['dialogue'])
#     print(dashline)
#     print(f"SUMMARY: {i+1}")
#     print(library['test'][index]['summary'])
#     print(dashline)
#     print(f"MODEL GENERATED SUMMARY: {i+1}")
#     prompt= library['test'][index]['dialogue']
#     prompt= f"""dialogue:
#                 {prompt}
#                 whay is going on ?
#     """
#     tokenized_inps = tokenizer(prompt,return_tensors='pt').input_ids
#     outPut = tokenizer.decode(model.generate(tokenized_inps,generation_config)[0],skip_special_tokens=True)
#     print(dashline)
#     print(outPut)

# ------------------------------------------few shots inference summarizer with instruction prompt---------------------------------

sample_indices = [40,60,30]
target_indice = 200

def make_summary(sample,target):
    prompt = '\n'.join('dialogue: \n'+ library['test'][index]['dialogue']+ '\n summary: \n' + library['test'][index]['summary'] for i,index in enumerate(sample))
    prompt += f"""
        dialogue: \n' {library['test'][target]['dialogue']} \nsummary: 
    """
    print(prompt)
    inputs = tokenizer(prompt,return_tensors='pt').input_ids
    outPut = tokenizer.decode(model.generate(inputs,generation_config)[0],skip_special_tokens=True)
    return outPut

summary = make_summary(sample_indices,target_indice)
print('\n'+summary)
