import pickle
import os
import copy
import lz4.frame
import datetime

def save_kv_cache(file_name,cache_kv,compress=True):
    
    if compress:
        cache_kv = lz4.frame.compress(pickle.dumps(cache_kv))
        with open(file_name, 'wb') as f:
            f.write(cache_kv)
    else:
        with open(file_name, 'wb') as f:
            pickle.dump(cache_kv, f)

def load_kv_cache(file_name,decompress=True,cache_ram=None):
    start_datetime = datetime.datetime.now()
    if cache_ram is None:
        if decompress:
            start_datetime_load = datetime.datetime.now()
            with open(file_name, 'rb') as f:
                compressed_data = f.read()
            print(f"Cache loaded from file in {datetime.datetime.now() - start_datetime_load} size {len(compressed_data)}")
            start_datetime_decompress = datetime.datetime.now()
            cache_kv = pickle.loads(lz4.frame.decompress(compressed_data))
            print(f"{os.path.basename(file_name)} file size {len(compressed_data)} decompressed size {len(pickle.dumps(cache_kv))}")
            print(f"Cache decompressed in {datetime.datetime.now() - start_datetime_decompress} ")
            print(f"Cache loaded from compress file and decompressed in {datetime.datetime.now() - start_datetime} ")
        else:
            with open(file_name, 'rb') as f:
                cache_kv = pickle.load(f)
            print(f"Cache loaded from file in {datetime.datetime.now() - start_datetime}")
    else:
        try:
            cache_kv = cache_ram.get_or_load(file_name)
            print(f"Cache loaded from cache_ram in {datetime.datetime.now() - start_datetime} ")
            print(cache_ram.get_stats())
            #get_stats=cache_ram.get_stats()
            #print(f"Cache stats: {get_stats}")
        except Exception as e:
            print(f"Error loading cache file {file_name}: {e}")
            cache_kv = None
    return cache_kv

def create_one_text(ragas_dataset):
    tmp_ragas_dataset = copy.copy(ragas_dataset)
    
    sysystem_str = ""
    prev_con=None
    for i, example in enumerate(tmp_ragas_dataset):
        if  prev_con is None:
            prev_con=example["retrieved_contexts"][0]
            sysystem_str += example["retrieved_contexts"][0] + "\n\n"
        else:
            if prev_con != example["retrieved_contexts"][0]:
                sysystem_str += example["retrieved_contexts"][0] + "\n\n"
    return sysystem_str
def create_kv_cache(llm,ragas_dataset):
    sysystem_str=" You are an assistant who answers questions based only on the information in the context \n\n Context:\n\n"
    sysystem_str +=create_one_text(ragas_dataset)
    print(f" mysystem_kv len: {len(sysystem_str)}") 
    llm.client.reset()
    _ = llm.invoke(sysystem_str)
    cache_kv = llm.client.save_state()
    return cache_kv,sysystem_str

def create_kv_cache_in_dataset(llm,ragas_dataset):
    system = " You are an assistant who answers questions based only on the information in the context \n\n Context:\n\n"
    tmp_ragas_dataset = copy.copy(ragas_dataset)
    
    for i, example in enumerate(tmp_ragas_dataset):
        mysystem_kv = example["retrieved_contexts"][0] 
        llm.client.reset()
        _ = llm.invoke(system + mysystem_kv)
        cache_kv = llm.client.save_state()
        tmp_ragas_dataset[i]["cache_kv"] = cache_kv
    return tmp_ragas_dataset