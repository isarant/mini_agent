import os
import datetime
import psutil
import copy
from llama_cpp import Llama
import logging
import sys
import json
from gsevalute import *
import gc
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

from custom_agent.gen_agent import Gen_Agent
from custom_agent.chatml import ChatML
from  custom_agent.cache_ram import *
import datetime 

logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    filename='/home/giannis/mini_agent/logs/evalute_llms_Squad.log', filemode='w')
logger = logging.getLogger(__name__)

def system_metrics():
        process = psutil.Process(os.getpid())
        mem = process.memory_info().rss / 1024**2
        cpu = process.cpu_percent(interval=0.1)
        # print("Ram usage before dataset: ",mem)
        # print("CPU usage before dataset: ",cpu)
        return mem,cpu

class Custom_Evaluate():
    def __init__(self,
                model_path=None , 
                model_name=None, 
                json_path=None,
                template='Chat',
                max_tokens=4000,
                rec_num=None,
                 
                 ):
        
        self.model_path=model_path
        self.max_tokens=max_tokens
        self.model_name=model_name
        self.template=template
        self.rec_num=rec_num
        self.json_path=json_path
        self.method_name=None
        self.kv_cache=DualLevelCache(capacity_bytes_ram=None,
                                     capacity_bytes_disk=None,
                                     tmp_dir='tmp_cache',
                                     aging_factor=1e-3,
                                     cleanup_on_delete=True,
                                     use_dual_level_cache=False)
        
        if self.json_path is not None:
            with open(self.json_path, 'r') as f:
                self.dataset = json.load(f) 
            if self.rec_num is not None:
                self.dataset = self.dataset[:min(self.rec_num, len(self.dataset))]  # Περιορισμός μεγέθους
                print(f"Loaded dataset size: {len(self.dataset)}")
            else:
                print(f"Loaded dataset size: {len(self.dataset)}")
        else:
            self.dataset = None
        if self.model_path is not None and self.model_name is not None:
            self.llm=self.load_llm(self.model_path,self.max_tokens)
            start = datetime.datetime.now()
            chat_ml =ChatML(self.model_name, logger)
            self.agent = Gen_Agent(llm=self.llm,
                                   model_name=self.model_name,
                                   save_folder=None,
                                   chat_ml=chat_ml,
                                   logger=logger)
            self.llm.reset()
            print(f"Model initialized in {datetime.datetime.now() - start}")
            print(f"Initializing model: {self.model_name}  (family: {chat_ml.family})")
    
    def system_metrics(self):
        process = psutil.Process(os.getpid())
        mem = process.memory_info().rss / 1024**2
        cpu = process.cpu_percent(interval=0.1)
        # print("Ram usage before dataset: ",mem)
        # print("CPU usage before dataset: ",cpu)
        return mem,cpu
    def reset_llm(self):
        self.llm.reset()
        
    def load_llm(self,model_path,n_ctx=20000,max_tokens=20):
        # Αρχικοποίηση του μοντέλου
        llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=512,
            n_threads=os.cpu_count()-2,
            verbose=False,
        )
        return llm
    
    def myprints(self,example,response,elapsed_time,mem,cpu,context=None):
        context = None
    # return 0
        if context is not None:
            print(context)
        #     print('_'*30)
        # print("Question:", example["user_input"])
        # print('_'*30)
        # print("Answer:", response)
        # print('_'*30)
        # print("reference:", example["reference"])
        # print('_'*30)
        # # print(f"Χρόνος εκτέλεσης: {elapsed_time.total_seconds()} δευτερόλεπτα")
        # # print(f"CPU usage: {cpu}%")
        # # print(f"RAM usage: {mem} MB")
        
        # print('*'*30)
    def get_method_name(self):
        return self.method_name
    def llm_context(self,
                    context=False,
                    kv_cache=False,
                    template='Chat'
                    ):
        
        if context :
            if kv_cache:
                self.method_name = "Context with KV Cache"
            else:
                self.method_name = "Context without KV Cache"
        else:
            self.method_name = "No Context"
        
        lls_results = {}
        mem,cpu=self.system_metrics()
        lls_results["model_ctx"] = self.llm.n_ctx
        lls_results["method_name"] = self.method_name
        lls_results["mem_before_inference"] = mem
        lls_results["cpu_before_inference"] = cpu
        lls_results["items"] = []
        
        
        for i, example in enumerate(self.dataset):
            if template == 'prompt':
                if context:
                    user_prompt=f"""{system_prompt} Question: {example["question"]} . Answer in no more than 3 words. Write your answer in the following format: <answer>  </answer>"""
                    system_prompt=None
                else:
                    user_prompt=f"""Question: {example["question"]} . Answer in no more than 3 words. Write your answer in the following format: <answer>   </answer>   """
                    system_prompt=None

            else:
                if context:
                    system_prompt = f"""{example["System_context"]}"""
                    user_prompt = f"""Question: {example["question"]} . Answer in no more than 3 words. Write your answer in the following format: <answer> </answer>"""
                else:
                    system_prompt = None
                    user_prompt = f"""Question: {example["question"]} . Answer in no more than 3 words. Write your answer in the following format: <answer>  </answer>"""
                
            start_datetime = datetime.datetime.now()

            start_invoke_time = datetime.datetime.now()
            if kv_cache:
                (response_think, 
                response_tool_call, 
                response_answer,
                prompt_tokens_count,
                response_tokens_count,
                time_load_cache_file,
                time_load_cache) = self.agent.Query_with_kv_cache(cache_file=example["kv_cache_file_name"],
                                                          system_prompt=None,
                                                          user_prompt=user_prompt,
                                                          reset=True)
                time_rag = None
            else:
                (response_think, 
                response_tool_call, 
                response_answer,
                prompt_tokens_count,
                response_tokens_count) = self.agent.simple_query(system_prompt=system_prompt,
                                               user_prompt=user_prompt,reset=True)
                time_rag = None
                time_load_cache_file=None
                time_load_cache=None    
                
            self.dataset[i]["response"]=response_answer
            print(f"Example {i+1}/{len(self.dataset)}")
            print(f"{self.method_name} , Model: {self.model_name}")
            print(f"Question: {example['question']}")
            print(f"Answer: {response_answer}")
            print(f"Reference: {example['reference']}")
            print("#"*50)
            elapsed_time_invoke = datetime.datetime.now() - start_invoke_time

            elapsed_time = datetime.datetime.now() - start_datetime
            mem,cpu=self.system_metrics()
            self.myprints(example,response_answer,elapsed_time,mem,cpu,None)
            
            lls_results["items"].append(
                {"mem_usage": mem,
                "cpu_usage": cpu,
                "time_usage": elapsed_time,
                "time_rag": time_rag,
                "time_load_cache_file": time_load_cache_file,
                "time_load_cache": time_load_cache,
                "time_invoke": elapsed_time_invoke,
                "response_tokens": response_tokens_count,
                "prompt_tokens": prompt_tokens_count
            })
        return self.dataset,lls_results

models=[
       {"model_name": "Llama-3.2-3B-Instruct-Q4_K_M",
        "model_path": "/home/giannis/mini_agent/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "max_tokens": 4000,
        "template": 'Chat',
        "rec_num": 2000,
        "contype":[
                    {"context":False,"kv_cache":False},
                    {"context":True,"kv_cache":False},
                    {"context":True,"kv_cache":True}
		],
        "json_path":"/home/giannis/mini_agent/llm_datasets/cache_squad_Llama-3.2-3B-Instruct-Q4_K_M/Llama-3.2-3B-Instruct-Q4_K_M_kv_cache.json"
       },
       {"model_name": "Qwen3.5-2B.Q4_K_M",
        "model_path": "/home/giannis/mini_agent/models/Qwen3.5-2B.Q4_K_M.gguf",
        "max_tokens": 4000,
        "template": 'Chat',
        "rec_num": 2000,
        "contype":[
                    {"context":False,"kv_cache":False},
                    {"context":True,"kv_cache":False},
                    {"context":True,"kv_cache":True}
	          ],
        "json_path":"/home/giannis/mini_agent/llm_datasets/cache_squad_Qwen3.5-2B.Q4_K_M/Qwen3.5-2B.Q4_K_M_kv_cache.json"
       },
      
    #   {"model_name": "Qwen3.5-2B.Q4_K_M",
    #          "model_path": "/home/giannis/mini_agent/models/Qwen3.5-2B.Q4_K_M.gguf",
    #          "max_tokens": 4000,
    #          "template": 'Chat',
    #          "rec_num": 10,
    #          "contype":[{"context":True,"kv_cache":True}],
    #          "json_path":"/home/giannis/mini_agent/llm_datasets/cache_squad_Qwen3.5-2B.Q4_K_M/Qwen3.5-2B.Q4_K_M_kv_cache.json"
    #          },
]
if __name__ == "__main__":
    total_results = []
    mem1,cpu1 = system_metrics()
    mem2,cpu2 = system_metrics()
    mem3,cpu3 = system_metrics()
    print('#'*100)
    print(f"Metrics before loading dataset: Start model RAM: {mem1}, Start model CPU: {cpu1}, RAM after load Dataset: {mem2}, CPU after load Dataset: {cpu2}, RAM after load model: {mem3}, CPU after load model: {cpu3}")
    print('#'*100)
    for model in models:
        model_name = model['model_name']
        model_path = model['model_path']
        json_path = model['json_path']
        max_tokens = model['max_tokens']
        template = model['template']
        rec_num = model['rec_num']
        model_results=[]
        evaluator = Custom_Evaluate(model_path=model_path,
                                model_name=model_name,
                                json_path=json_path,
                                max_tokens=max_tokens,
                                template=template,
                                rec_num=rec_num)
        for contype in model["contype"]:
            llm_dataset,lls_results=evaluator.llm_context(context=contype["context"],
                                              kv_cache=contype["kv_cache"],
                                              template=template)
            result_Bert = Bert_score(llm_dataset)
            result_SQUaD = SQUaD_Score(llm_dataset)
            result_average = average_lls_results(lls_results)
            #try:
            #    results_cache_ram = cache_ram.get_stats() if cache_ram is not None else None
            #    print(results_cache_ram)
            #except:
            #    results_cache_ram = None
            result = {"model_name":evaluator.model_name,
                        "method_name":evaluator.get_method_name(),
                        "Bert":result_Bert,
                        "SQUaD":result_SQUaD,
                        "average":result_average,
                        #"cache_ram_results": results_cache_ram,
            }
            model_results.append(result)
        gc.collect()
        print('#'*100)
        model_dict={"model_name":model['model_name'],
                                  "Strart model RAM":mem1,
                                    "Strart model CPU":cpu1,
                                    "RAM After load dataset":mem2,
                                    "CPU After load dataset":cpu2,
                                    "RAM Aftem load model":mem3,
                                    "CPU After load model":cpu3,
                                    "results":model_results,
                                    }
        with open(f"results_Squad_{model['model_name']}.json", "w") as f:
            json.dump(model_dict, f, indent=4)
        total_results.append(model_dict)
        print(f"Model: {model['model_name']} completed")
        print('#'*100)
        print('#'*100)
with open("results_Squad.json", "w") as f:
    json.dump(total_results, f, indent=4)
