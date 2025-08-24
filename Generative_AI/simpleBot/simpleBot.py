# from datasets import load_dataset
from transformers import GenerationConfig,AutoModelForSeq2SeqLM, AutoTokenizer,LlamaTokenizer,AutoModelForCausalLM
from dotenv import load_dotenv
import os

load_dotenv()
# Load the SQuAD dataset
# dataset = load_dataset("knkarthick/dialogsum")
hf_token = os.loadenv("HF_TOKEN")
# Load the model and tokenizer
model_name = "deepseek-ai/DeepSeek-V3-0324"
model = AutoModelForCausalLM.from_pretrained(model_name,token= hf_token)
tokenizer = AutoTokenizer.from_pretrained(model_name,token= hf_token)
dash_line = '-' * 100
# generation_config = GenerationConfig(max_new_tokens=50)
# generation_config = GenerationConfig(max_new_tokens=10)
# generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=0.1)
# generation_config = GenerationConfig(max_new_tokens=50, do_sample=True, temperature=0.5)
generation_config = GenerationConfig(max_new_tokens=200, do_sample=True, temperature=1.2,top_k= 30,top_p= 1)
i=1
print('dds')
while (i):
    context = input("enter your prompt here enter 'exit' as a killswitch: ")
    if context == 'exit':
        i = 0
        break
    inputs = tokenizer(context, return_tensors='pt')
    response = model.generate(inputs.input_ids,generation_config)
    output = tokenizer.decode(response[0],skip_special_tokens=True)
    print(dash_line)
    print(f'MODEL GENERATED RESPONSE:\n{output}\n')
    # i = input(f'do you still want to use the model? (Yes or No):')

