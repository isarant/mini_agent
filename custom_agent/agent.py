
from email.mime import text
from urllib import response

from llama_cpp import Llama
import re
import json
from datetime import datetime as dt
import logging
from chatml import ChatML
from cache_ram import *
import xml.etree.ElementTree as ET

from tools import *
sum_token=0

class Agent():
    def __init__(self, llm, model_name: str,chat_ml:ChatML, tools: list, logger: logging.Logger):
        self.logger = logger
        self.llm=llm
        self.tools = tools
        self.chat_ml = chat_ml
        self.model_name = model_name
        self.messages : list = []
        self.cache_kv = DualLevelCache(capacity_bytes_ram = None,
                                       capacity_bytes_disk = None,
                                       tmp_dir = 'tmp', 
                                       aging_factor = 0.001,
                                       cleanup_on_delete = True,
                                       use_dual_level_cache = False,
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
            # self.logger.info(f"  Response generated {dt.now() - start}")
            return f"{raw}"
        except Exception as e:
            self.logger.error(f"<answer>Error generating response: {e}</answer>")
            return f"<answer>Error generating response: {e}</answer>"
    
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
            self.logger.warning(f"'error': 'Unknown tool '{tool_name}'")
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
        sum_token =sum_token + len(tokens)   
        return tokens

    def create_kv_cache(self, system_prompt: str) -> dict:
       
        cache_file = self.cache_kv.create_filename_from_context(context=system_prompt,
                                                                model_name = self.model_name)
        if not os.path.exists(cache_file):
            self.logger.info("Building KV cache for system prompt...")
            start = dt.now()

            tokens = self.__tokenize_block(self.chat_ml.format_system_block(system_prompt, self.model_name))
            self.logger.info(f"  System prompt tokens: {len(tokens)}")

            self.llm.reset()
            self.llm.eval(tokens)

            cache_kv = self.llm.save_state()
            self.cache_kv.store_to_disk(key = cache_file,
                                        data = cache_kv, 
                                        context = system_prompt,
                                        compress = True)
            self.logger.info(f"Create KV cache from {cache_file}")
            return {'filename':cache_file, 'cache_kv_data':cache_kv}
        else:
            self.logger.info(f"Loading KV cache from {cache_file}")
            return {'filename':cache_file, 'cache_kv_data':self.cache_kv.get_or_load(filename = cache_file,
                                             decompress = True)}
    
    def simple_query(self, query: str,reset:bool=True) -> str:
        if reset:
            self.llm.reset()
        self.llm.eval(self.__tokenize_block( self.chat_ml.format_user_block(query, self.model_name)))
        response = self.__generate(max_tokens=1024, temp=0.0)
        self.logger.info(f"Generated response: {response}")

        return response
    
                
    def run_agent(self,query: str, cache_kv : any = None, system_prompt :str = None, max_token :int = 200,max_steps: int = 5) -> str:
        global sum_token 
        sum_token = 0
        query = query.strip()
        
        self.llm.reset()
        if cache_kv :
            self.llm.load_state(cache_kv)
        else:
            if system_prompt:
                start = dt.now()
                chat_str = self.chat_ml.format_system_block(system_prompt, self.model_name)
                self.messages.append(chat_str) 
                self.llm.eval(self.__tokenize_block( chat_str))
                self.logger.info(f"System Prompt Evaluate {dt.now() - start}")
                
        
        start = dt.now()
        query = query.strip()
        chat_str = self.chat_ml.format_user_block(query, self.model_name)
        self.messages.append(chat_str) 
        self.llm.eval(self.__tokenize_block( chat_str))
        self.logger.info(f"Cache_KV evaluate {dt.now() - start}")

        for step in range(max_steps):
            self.logger.info(f"\n[Step {step + 1}] Generating...")
           
            start_response_time = dt.now()
            response = self.__generate(max_tokens=max_token, temp=0.0)
            self.logger.info(f"[Step {step + 1}] Generated response: {response} Time {dt.now() - start_response_time}")
            self.messages.append(response)

            parsed_list = self.__parse_response(response)
            
            tools=parsed_list[1]
            answer=parsed_list[2]
            if len(tools) > 0:
                try:
                    tools_results=[]
                    for tool in tools:
                        try:     
                            tools_json = json.loads(tool)
                            tool_id = tools_json.get("id","")
                            tool_name = tools_json.get("name","")
                            args = tools_json.get("args", {})
                        except Exception as e:
                            self.logger.error(f"JSON Tool Error {e}")
                            if not "<tool_call>" in tool:
                                tool="<tool_call>"+tool
                            if not "</tool_call>" in tool:
                                tool=tool+"</tool_call>"
                            root = ET.fromstring(tool)
                            tool_id="" if root.findtext("id") is None else root.findtext("id")
                            tool_name = root.findtext("name")
                            args = {} if root.findtext("parameters") is None else root.findtext("parameters")
                        if len(tool_name)>0 and tool_name is not None:
                            tools_results.append (
                                        {'id': tool_id, 
                                            'tool_name': tool_name,
                                            'result': self.__execute_tool(tool_name, args)}
                                        )    
                    for t in tools_results:
                        self.logger.info(f"[Tool] : {t["tool_name"]} {t["result"]}")     
                                        
                    chat_str = self.chat_ml.format_tools_results_block(tools_results, self.model_name)
                    self.messages.append(chat_str)
                    self.llm.eval(self.__tokenize_block( chat_str))
                except Exception as e:
                    self.logger.error(f"Error {e}")   
                    tools_results.append ({
                                        'id': '', 
                                        'tool_name': "No tools",
                                        'result': f"Tools Error No Response from Tools Errro:{e}"
                                        }) 
                    chat_str = self.chat_ml.format_tools_results_block(tools_results, self.model_name)
                    self.messages.append(chat_str)
                    self.llm.eval(self.__tokenize_block( chat_str))   
                
            elif len(answer)>0:
                return f"{answer}" 
        return "[Max steps reached without final answer]"

