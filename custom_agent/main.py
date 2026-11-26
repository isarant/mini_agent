from llama_cpp import Llama
from datetime import datetime as dt
import os
import json
import logging
from system_prompt import *
from  agent import *
from tools import *

logging.basicConfig( level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    filename='app.log', filemode='w')
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────

def main():
    # ── Pick your model here ──────────────
    model_name = "Qwen3.5-2B.Q4_K_M"
    # model_name = "Llama-3.2-3B-Instruct-Q4_K_M"
    # model_name = "llama-3.2-1b-instruct-q4_0" 
    # model_name = "tinyllama-1.1b-chat-v1.0.Q4_K_M"
    # model_name = "Qwen3-0.6B-Q4_K_M"
    # model_name = "Llama-3.2-1B-Instruct-Q4_K_M"
    # ──────────────────────────────────────

    model_path = f"/home/giannis/mini_agent/models/{model_name}.gguf"
    current_date = dt.now().strftime("%Y-%m-%d")
    system_prompt = make_system_prompt(current_date)
 
    
    start = dt.now()
    llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        n_batch=512,
        n_threads=os.cpu_count()-2,
        verbose=False,
    )
    chat_ml =ChatML(model_name, logger)
    agent = Agent(llm, model_name,chat_ml, TOOLS,  logger)
    logger.info(f"Model initialized in {dt.now() - start}")
    logger.info(f"Initializing model: {model_name}  (family: {chat_ml.family})")

    dict_cache_kv = agent.create_kv_cache(system_prompt)
    
    invalid_count = 0
    while True:
        query = input("\nEnter your query (or 'exit'): ").strip()
        if query.lower() == "exit":
            llm.close()
            break
        start = dt.now()
        str_date_time = dt.now().strftime("%Y-%m-%d %H:%M:%S")
        try:    
            query_json = json.loads(query)
            # how ind  key Humidity if exist in garden_status json
            
            if query_json.get('Date_Time') is not None:
                garden_status["Date_Time"]=query_json["Date_Time"] 
            else:
                garden_status["Date_Time"]=str_date_time    
                
            if query_json.get('Day_Night') is not None:
                now = dt.now(s["sunrise"].tzinfo)
                if s["sunrise"] <= now <= s["sunset"]:
                    Day_Night="Day"
                else:
                    Day_Night="Night"
                    Day_Night="Day"
                
                garden_status["Day_Night"]=Day_Night
            if  query_json.get('Humidity') is not None:
                
                if int(query_json["Humidity"][-2:]) < 40:
                    garden_status["Humidity"]=  query_json["Humidity"] +" - Low"
                elif int(query_json["Humidity"][-2:]) > 70:
                    garden_status["Humidity"]= query_json["Humidity"] +" - High"
                else:
                    garden_status["Humidity"]= query_json["Humidity"] +" - Normal"
            
            if query_json.get('Temperature') is not None :
                if int(query_json["Temperature"][-3:]) < 20:
                    garden_status["Temperature"]=  query_json["Temperature"] +" - Cold"
                elif int(query_json["Temperature"][-3:]) > 30:
                    garden_status["Temperature"]=  query_json["Temperature"] +" - Hot"
                else:
                    garden_status["Temperature"]=  query_json ["Temperature"] +" - Normal"
                
                
            if query_json.get('Windows_Status') is not None:
                garden_status["Windows_Status"]=query_json["Windows_Status"]
                
            if query_json.get('Watering_System') is not None:
                garden_status["Watering_System"]=query_json["Watering_System"]
                
            # query = f"""This is the Current Garden Status: {json.dumps(garden_status)} ,
            # Decide based on the Current Garden Status and the GARDEN MANAGEMENT RULES what tools you should be used and the response answare you should give. 
            # """
            query= f"System call, New observation of Current Garden Status"
            
            
        
        except Exception as e:
            logger.error(f"Error parsing query: {e}")
            #query = f"Current Date and Time: {str_date_time} \nCurrent Garden Status: {json.dumps(garden_status)} \nUser Query: {query}"
        query = f"""Current Date and Time: {str_date_time}, 
        Query : {query},
        info : Decide based on the Current Garden Status and the GARDEN MANAGEMENT RULES ."""
        #info : Decide based on the Current Garden Status and the GARDEN MANAGEMENT RULES what tools you should be used and the response answare you should give."""
        if chat_ml.family == "qwen35":
                query = query + " Your <think> must be very sort , no more than 20 words"
                max_token = 700
        else:
                max_token =  200
                
        query=query.strip()
        answer = agent.run_agent(cache_kv = dict_cache_kv["cache_kv_data"],
                                 query = query,
                                 max_token = max_token,
                                 max_steps = 8)
        # with open("/home/giannis/mini_agent/cache/3ecc47921f802f786ab0668393fb19f0_Llama-3.2-1B-Instruct-Q4_K_M_kv_cache.txt","r")as f:
        #     system_prompt=f.read()
        # answer = agent.run_agent(cache_kv = None,
        #                         system_prompt=system_prompt,
        #                         query = query,
        #                         max_token = max_token,
        #                         max_steps=8)
                
        logger.info("*"*30)
        logger.info(f"Final Answer: {answer}")
        logger.info(garden_status)
        logger.info("*"*30)
        logger.info(f"Total time: {dt.now() - start}")
        #logger.info(agent.simple_query("How many tools are you used, give me the names of tools?",reset=False))
        #logger.info(agent.simple_query("Is the GARDEN STATUS in accordance with the GARDEN MANAGEMENT POLICY ?",reset=False))

if __name__ == "__main__":
    main()