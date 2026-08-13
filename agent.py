
from email.mime import text
from urllib import response

from llama_cpp import Llama
import re
import json
from datetime import datetime as dt
import logging
from chatml import ChatML
from kv_cache import *
import hashlib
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
                # print(f" Generated tokens: {len(generated)} ")
            raw = self.llm.detokenize(generated).decode("utf-8", errors="ignore").strip()
            print(f"  Response generated {dt.now() - start}")
            return f"{raw}"
        except Exception as e:
            return f"<answer>Error generating response: {e}</answer>"
    
    def __parse_response(self,response: str) -> list:
        try:
            print (f"  Raw response: {response}")
            match = re.search(r"<think>(.*?)</think>", response, flags=re.DOTALL)
            if match:
                response_think = match.group(1).strip()
            else:
                response_think = None
            matches = re.findall(r"<tool_call>(.*?)</tool_call>", response, flags=re.DOTALL)
            if len(matches) > 0:
                response_tool_call = matches
            else:
                response_tool_call = None
            match = re.search(r"<answer>(.*?)</answer>", response, flags=re.DOTALL)
            if match:
                response_answer = match.group(1).strip()
            else:
                response_answer = None
            return (response_think, response_tool_call, response_answer)
        except:
            return None
        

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

    def create_kv_cache(self, system_prompt: str):
        hash_code = hashlib.md5(system_prompt.encode("utf-8")).hexdigest()
        cache_file = os.path.join(os.getcwd(), f"{hash_code}_{self.model_name}_kv_cache.pkl")

        if not os.path.exists(cache_file):
            print("Building KV cache for system prompt...")
            start = dt.now()

            tokens = self.__tokenize_block(self.chat_ml.format_system_block(system_prompt, self.model_name))
            print(f"  System prompt tokens: {len(tokens)}")

            self.llm.reset()
            self.llm.eval(tokens)

            cache_kv = self.llm.save_state()
            save_kv_cache(cache_file, cache_kv)
            with open(cache_file.replace(".pkl", ".txt"), 'w') as f:
                f.write(system_prompt)
            print(f"  Cache saved in {dt.now() - start}")
            return cache_kv
        else:
            print(f"Loading KV cache from {cache_file}")
            return load_kv_cache(cache_file, decompress=True)
    
    def simple_query(self, query: str,reset:bool=True) -> str:
        if reset:
            self.llm.reset()
        self.llm.eval(self.__tokenize_block( self.chat_ml.format_user_block(query, self.model_name)))
        response = self.__generate(max_tokens=1024, temp=0.0)
        self.logger.info(f"Generated response: {response}")

        return response
            
    def run_agent(self, cache_kv, query: str, max_steps: int = 5) -> str:
        global sum_token 
        sum_token = 0
        query = query.strip()
        print(f"\n{'='*50}")
        print(f"Query: {query}")
        print(f"{'='*50}")

        self.llm.reset()
        self.llm.load_state(cache_kv)
        
        start = dt.now()
        query = query.strip()
        chat_str = self.chat_ml.format_user_block(query, self.model_name)
        self.messages.append(chat_str) 
        self.llm.eval(self.__tokenize_block( chat_str))
        print(f"  llm.eval {query}  {dt.now() - start}")

        for step in range(max_steps):
            print(f"\n[Step {step + 1}] Generating...")
            response = self.__generate(max_tokens=1024, temp=0.0)
            self.logger.info(f"[Step {step + 1}] Generated response: {response}")
            self.messages.append(response)

            parsed_list = self.__parse_response(response)
            if parsed_list is None or step==max_steps-1:
                print("[Warning] Failed to parse JSON, sending correction...")
                # correction = json.dumps({"error": "Invalid response. Respond with a valid JSON object only."})
                correction =  f"""Previous response
{response}
From previous chat create a Final answer. 
Final answer must be 
<tool_call> or <answer> only.
                """
                chat_str = self.chat_ml.format_user_block(correction, self.model_name)
                self.messages.append(chat_str)
                self.llm.eval(self.__tokenize_block( chat_str))
                continue
            if len(parsed_list) != 3:
                print("[Warning] Unexpected parsed list length, sending correction...")
                correction =  f"""Previous response
{response}
From previous chat create a Final answer.
Final answer must be
<tool_call> or <answer> only.
                """
                
                chat_str = self.chat_ml.format_user_block(correction, self.model_name)
                self.messages.append(chat_str)
                self.llm.eval(self.__tokenize_block( chat_str))
                continue
            
            if len(parsed_list) == 3:
                tools=parsed_list[1]
                answer=parsed_list[2]
                if tools is not None and len(tools) > 0:
                    try:
                        tools_results=[]
                        for tool in tools:
                            
                            tools_json = json.loads(tool)
                            tool_id = tools_json.get("id","")
                            tool_name = tools_json.get("name","")
                            args = tools_json.get("args", {})
                            tools_results.append ({'id': tool_id, 'result': self.__execute_tool(tool_name, args)})
                        
                        chat_str = self.chat_ml.format_tools_results_block(tools_results, self.model_name)
                        self.messages.append(chat_str)
                        self.llm.eval(self.__tokenize_block( chat_str))
                        print(f"[Tool]: {tool_name}  Args: {args}")    
                    except json.JSONDecodeError:
                        tool_result = json.dumps({"error": "Failed to parse tool_call JSON."})
                        tool_result = f""" Example of tool_call JSON format:
                        <tool_call>

{{
    "name":"...",
    "arguments":{{...}},
    "reasoning":"... Brief explanation of why this tool is being used. ..."
}}

</tool_call>"""
                        chat_str = self.chat_ml.format_tools_results_block([{'id': '', 'result': tool_result}], self.model_name)
                        self.messages.append(chat_str)
                        self.llm.eval(self.__tokenize_block(chat_str))
                    #print(f"[Result]: {tool_result}")
                elif answer is not None and answer.strip() != "":
                        return f"{answer}" 
        return "[Max steps reached without final answer]"

