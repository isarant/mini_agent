
from email.mime import text
from urllib import response

from llama_cpp import Llama
import re
import json
from datetime import datetime as dt
import logging
from custom_agent.chatml import ChatML
from custom_agent.cache_ram import *
import hashlib
import custom_agent.system_prompt as system_prompt
from custom_agent.tools import *
sum_token=0

class Gen_Agent():
    def __init__(self, llm, model_name: str,save_folder :str,chat_ml:ChatML, logger: logging.Logger):
        self.logger = logger
        self.llm=llm
        self.chat_ml = chat_ml
        self.model_name = model_name
        self.save_folder= save_folder
        self._kv_cache=DualLevelCache(capacity_bytes_ram=None,
                                     capacity_bytes_disk=None,
                                     tmp_dir='tmp_cache',
                                     aging_factor=1e-3,
                                     cleanup_on_delete=True,
                                     use_dual_level_cache=False,
                                     logger = logger)    

    def __generate(self, max_tokens=512, temp=0.0) -> str:
        try:
            start = dt.now()
            generated = []
            for _ in range(max_tokens):
                token = self.llm.sample(top_p=0.9, temp=temp, repeat_penalty=1.2)
                if token == self.llm.token_eos():
                    break
                generated.append(token)
                self.llm.eval([token])
            raw = self.llm.detokenize(generated).decode("utf-8", errors="ignore").strip()
            print(f"  Response generated {dt.now() - start}")
            return f"{raw}",len(generated)
        except Exception as e:
            return f"<answer>Error generating response: {e}</answer>",None
    
    def __parse_response(self,response: str) -> tuple[str, list, str]:
        try:
            
            match = re.search(r"<think>(.*?)</think>", response, flags=re.DOTALL)
            if match:
                response_think = match.group(1).strip()
                response=response.replace(match.group(0), "")
            else:
                response_think = ''
            matches = re.findall(r"<tool_call>(.*?)</tool_call>", response, flags=re.DOTALL)
            if len(matches) > 0:
                response_tool_call = matches
                for match in matches:
                    response = response.replace(f"<tool_call>{match}</tool_call>", "")
            else:
                response_tool_call = ''
            match = re.search(r"<answer>(.*?)</answer>", response, flags=re.DOTALL)
            
            if match:
                response_answer = match.group(1).strip()
            else:
                response_answer = response.strip() if response.strip() else ''
            return (response_think, response_tool_call, response_answer)
        except:
            return ("","","")
        

    def __execute_tool(self,tool_name: str, args: dict) -> str:
        if tool_name not in self.tools:
            return json.dumps({"error": f"Unknown tool '{tool_name}'"})

        fn = self.tools[tool_name]["fn"]

        try:
            result = fn(**args)
            return json.dumps(result, indent=2)
        except Exception as e:
            return json.dumps({"error": f"Tool execution failed: {e}"})
       
    def __tokenize_block(self, text: str) -> list:
        global sum_token 
        tokens = self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
        print("#"*30)
        sum_token =sum_token + len(tokens)   
        print(f"  Tokenized block: {len(tokens)} tokens Sum_toke {sum_token}")
        print("#"*30)
        return tokens
    
    def load_kv_cache_from_file(self, cache_file: str):
        if not os.path.exists(cache_file):
            raise FileNotFoundError(f"Cache file '{cache_file}' not found.")
        cache_kv =  self._kv_cache.get_or_load(cache_file)
        print(f"  KV cache loaded from {cache_file}")
        return cache_kv
    
    def create_kv_cache(self, system_prompt :str,user_prompt: str, compress: bool = True):
        if system_prompt is not None and user_prompt is not None:
                prompt=self.chat_ml.format_system_block(system_prompt + " " + user_prompt, self.model_name)+self.chat_ml.format_user_block(user_prompt, self.model_name)
        elif system_prompt is not None:
                prompt=self.chat_ml.format_system_block(system_prompt, self.model_name)
        elif user_prompt is not None:
                prompt=self.chat_ml.format_user_block(user_prompt, self.model_name)
        else:
                prompt=""
        hash_code = hashlib.md5(prompt.encode("utf-8")).hexdigest()
        cache_file = os.path.join(self.save_folder, f"{hash_code}_{self.model_name}_kv_cache.pkl")

        if not os.path.exists(cache_file):
            print("Building KV cache for system prompt...")
            start = dt.now()
            tokens = self.__tokenize_block(prompt)
            print(f"  Prompt  {prompt}")
            print(f"  prompt tokens: {len(tokens)}")

            self.llm.reset()
            self.llm.eval(tokens)

            cache_kv = self.llm.save_state()
            #save_kv_cache(cache_file, cache_kv,compress=compress)
            self._kv_cache.store_to_disk(key=cache_file,
                                           data=cache_kv,
                                           compress=compress)
            print(f"  Cache saved in {dt.now() - start}")
            return hash_code,cache_file,prompt
        else:
            print(f"Not Cache KV ")
            return hash_code,cache_file,prompt
    
    def Query_with_kv_cache(self, cache_file: str, system_prompt :str,user_prompt: str, reset: bool = True, max_tokens: int = 512, temp: float = 0.0) -> str:
        if reset:
            self.llm.reset()
        time_load_cache_file_start=dt.now()
        cache_kv = self.load_kv_cache_from_file(cache_file)
        time_load_cache_file=dt.now()-time_load_cache_file_start
        time_load_cache_start=dt.now()
        self.llm.load_state(cache_kv)
        time_load_cache=dt.now()-time_load_cache_start
        print(f"  KV cache loaded in {time_load_cache_file + time_load_cache}")

        if system_prompt is not None and user_prompt is not None:
                prompt=self.chat_ml.format_system_block(system_prompt + " " + user_prompt, self.model_name)+self.chat_ml.format_user_block(user_prompt, self.model_name)
        elif system_prompt is not None:
                prompt=self.chat_ml.format_system_block(system_prompt, self.model_name)
        elif user_prompt is not None:
                prompt=self.chat_ml.format_user_block(user_prompt, self.model_name)
        else:
                prompt=""
        tokens = self.__tokenize_block(prompt)
        prompt_tokens_count = len(tokens)
        self.llm.eval(tokens)
        response,response_tokens_count = self.__generate(max_tokens=1024, temp=0.0)
        self.logger.info(f"Generated response: {response}")
        response_think, response_tool_call, response_answer = self.__parse_response(response)
        return (response_think, 
                response_tool_call, 
                response_answer,
                prompt_tokens_count,
                response_tokens_count,
                time_load_cache_file,
                  time_load_cache)
    
    def simple_query(self,system_prompt :str,user_prompt: str,reset:bool=True) -> str:
        if reset:
            self.llm.reset()
        if system_prompt is not None and user_prompt is not None:
                prompt=self.chat_ml.format_system_block(system_prompt + " " + user_prompt, self.model_name)+self.chat_ml.format_user_block(user_prompt, self.model_name)
        elif system_prompt is not None:
                prompt=self.chat_ml.format_system_block(system_prompt, self.model_name)
        elif user_prompt is not None:
                prompt=self.chat_ml.format_user_block(user_prompt, self.model_name)
        else:
                prompt=""
        tokens = self.__tokenize_block(prompt)
        prompt_tokens_count = len(tokens)
        self.llm.eval(tokens)
        response,response_tokens_count = self.__generate(max_tokens=1024, temp=0.0)
        self.logger.info(f"Generated response: {response}")
        response_think, response_tool_call, response_answer = self.__parse_response(response)
        return (response_think, 
                response_tool_call, 
                response_answer,
                prompt_tokens_count,
                response_tokens_count)
            
    