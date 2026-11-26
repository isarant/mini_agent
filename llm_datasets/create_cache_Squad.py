from datasets import load_dataset
import shutil
import gc
from datetime import datetime as dt
import os
from llama_cpp import Llama
import logging
import sys



REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

from custom_agent.gen_agent import *
from custom_agent.chatml import ChatML
from llm_datasets.kv_cache import *

logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    filename='/home/giannis/mini_agent/logs/create_cache_squad.log', filemode='w')
logger = logging.getLogger(__name__)


def load_llm_rag(model_path,n_ctx=3000):
    # Αρχικοποίηση του μοντέλου
    llm = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_batch=512,
        n_threads=os.cpu_count()-2,
        verbose=False,
    )
    return llm

class Custom_Create_Cache():
    def __init__(self,
                 cache_directory = "chroma_db", 
                 model_path=None , 
                 model_name=None, 
                 max_tokens=2000,
                 template='Chat',
                 rec_num=None
                 ):
        
        self.cache_directory=cache_directory
        self.model_path=model_path
        self.max_tokens=max_tokens
        self.model_name=model_name
        self.template=template
        self.agent=None
        self.squad_subset=None
        self.rec_num=rec_num
        if self.model_path is not None and self.model_name is not None:
                llm = load_llm_rag(self.model_path,self.max_tokens)
                squad = load_dataset("squad", split="validation")
                
                if self.rec_num is not None:
                    self.squad_subset = squad.select(range(min(self.rec_num, len(squad))))  # Περιορισμός μεγέθους
                    print("squad size: ",len(squad))
                else:
                    self.squad_subset = squad
                print(f"squad subset size: {len(self.squad_subset)}")
                start = dt.now()
                chat_ml =ChatML(self.model_name, logger)
                self.agent = Gen_Agent(llm, self.model_name,self.cache_directory,chat_ml, logger)
                print(f"Model initialized in {dt.now() - start}")
                print(f"Initializing model: {self.model_name}  (family: {chat_ml.family})")
    
                #squad_subset = squad.select(range(min(500, len(squad))))  # Περιορισμός μεγέθους
                    
            
    def make_kv_cache(self):
        result_list=[]
        for i,example in enumerate(self.squad_subset):
            
            if self.template == 'Chat':
                system_context_str = f"""Context: {example["context"]}"""
                if "Qwen" in self.model_name:
                    system_context_str = f"{system_context_str} \n\n Think briefly — no more than 15 words — inside <think> tags before answering. "
                user_context_str=None
            else:
                system_context_str=None
                user_context_str = f"""Context: {example["context"]}"""
                if "Qwen" in self.model_name:
                    user_context_str = f"{user_context_str} \n\n Think briefly — no more than 15 words — inside <think> tags before answering. "


            hash_code,cache_file,prompt = self.agent.create_kv_cache(system_context_str,user_context_str)
            result_list.append({"id":i,
                                "kv_cache_file_name":cache_file,
                                "System_context":system_context_str,
                                "User_context":user_context_str,
                                "question":example["question"],
                                "reference": example["answers"]["text"][0] if example["answers"]["text"] else "",
                                }
                                )
            print(f"Processed {i+1}/{len(self.squad_subset)} examples. Cache file: {cache_file}")
        return result_list
    
    def create_db(self,group=False):
        start = dt.now()
        list_contexts=self.make_kv_cache()
        json_file_path = os.path.join(self.cache_directory, f"{self.model_name}_kv_cache.json")
        with open(json_file_path, "w") as json_file:
            json.dump(list_contexts, json_file, indent=4)
        print(f"Cache saved in {dt.now() - start}")
        print(f"Cache saved in {json_file_path}")
        print('*'*30)
        gc.collect()
               
       
        
        return None

if __name__ == "__main__":
    
    model_name = "Qwen3.5-2B.Q4_K_M"
    model_path = f"/home/giannis/mini_agent/{model_name}.gguf"

    cache_directory = f"/home/giannis/mini_agent/llm_datasets/cache_squad_{model_name}"
    if os.path.exists(cache_directory):
        print(f"Delete previous database {cache_directory}...")
        shutil.rmtree(cache_directory)
    os.makedirs(cache_directory, exist_ok=True)

    custom_rag=Custom_Create_Cache(cache_directory = cache_directory, 
                            model_name=model_name,
                            model_path=model_path, 
                            template='Chat',
                            max_tokens=4000,
                            rec_num=4000)
    custom_rag.create_db()
    print("Done squad_Qwen3.5-2B.Q4_K_M")
    
    model_name = "Llama-3.2-3B-Instruct-Q4_K_M"
    model_path = f"/home/giannis/mini_agent/{model_name}.gguf"

    cache_directory = f"/home/giannis/mini_agent/llm_datasets/cache_squad_{model_name}"
    if os.path.exists(cache_directory):
        print(f"Delete previous database {cache_directory}...")
        shutil.rmtree(cache_directory)
    os.makedirs(cache_directory, exist_ok=True)

    custom_rag=Custom_Create_Cache(cache_directory = cache_directory, 
                            model_name=model_name,
                            model_path=model_path, 
                            template='Chat',
                            max_tokens=4000,
                            rec_num=4000)
    custom_rag.create_db()
    print("Done squad_collection_Llama-3.2-3B-Instruct-Q4_K_M")
    
    
