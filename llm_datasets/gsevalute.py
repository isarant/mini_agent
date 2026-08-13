import os
import getpass
import evaluate
from bert_score import score
import pandas as pd


def Bert_score(dataset):
    #transformers.logging.set_verbosity_error()  # Turn off warnings

    predictions = [ex["response"] for ex in dataset]
    references = [ex["reference"] for ex in dataset]
    
    predictions = [pred.strip().replace('"','') for pred in predictions]
    references = [ref.strip().replace('"','') for ref in references]
    predictions = [' ' if pred == '' else pred for pred in predictions]
    references = [' ' if ref == '' else ref for ref in references]
    
    predictions = [pred if pred is not None else " " for pred in predictions]
    references = [ref if ref is not None else " " for ref in references]
    
    # Υπολογισμός BERTScore
    print("Υπολογισμός BERTScore...")
    print(f"Αριθμός παραδειγμάτων: {len(predictions)}")
    print(f"Αριθμός references: {len(references)}")
    print(f"{predictions}")
    print(f"{references}")
    try:
        P, R, F1 = score(predictions, references, lang="en")  

        # Εκτύπωση μέσου όρου F1
        print("_"*30)
        print(f"Μέσος όρος BERTScore P: {P.mean().item():.4f}")
        print(f"Μέσος όρος BERTScore R: {R.mean().item():.4f}")
        print(f"Μέσος όρος BERTScore F1: {F1.mean().item():.4f}")
        print("_"*30)
        result = {"BERTScore_P": P.mean().item(), "BERTScore_R": R.mean().item(), "BERTScore_F1": F1.mean().item()}
        return result
    except Exception as e:
        print(f"Σφάλμα κατά τον υπολογισμό του BERTScore: {e}")
        return {"BERTScore_P": 0.0, "BERTScore_R": 0.0, "BERTScore_F1": 0.0} 


def SQUaD_Score(dataset):
    squad_metric = evaluate.load("squad")
    # Δημιουργούμε λίστες με τα predictions και references
    predictions = []
    references = []
    for example in dataset:
        predictions.append({
            "prediction_text": example["response"],
            "id": str(example["id"])
        })
        references.append({
            "answers": {
                "answer_start": [0],
                "text": [example["reference"]]
            },
            "id": str(example["id"])
        })

    # Υπολογισμός EM και F1
    results = squad_metric.compute(predictions=predictions, references=references)
    print("_"*30)
    print(f"EM (Exact Match): {results['exact_match']/100:.2f}")
    print(f"F1 Score: {results['f1']/100:.2f}")
    print("_"*30)
    result = {"EM": results['exact_match']/100, "F1": results['f1']/100}
    return result

def HotPotQA_Score(dataset):
    return SQUaD_Score(dataset)
def average_lls_results(lls_results):
    cpu = []
    mem = []
    duration = []
    time_rag = []
    time_load_file_cache = []
    time_load_cache = []
    time_invoke = []
    response_tokens = []
    prompt_tokens = []
    
    for item in lls_results["items"]:
        cpu.append(item["cpu_usage"])
        mem.append(item["mem_usage"])
        duration.append(item["time_usage"].total_seconds() if item["time_usage"] is not None else 0)
        time_rag.append(item["time_rag"].total_seconds() if item["time_rag"] is not None else 0) 
        time_load_file_cache.append(item["time_load_cache_file"].total_seconds() if item["time_load_cache_file"] is not None else 0)
        time_load_cache.append(item["time_load_cache"].total_seconds() if item["time_load_cache"] is not None else 0)
        time_invoke.append(item["time_invoke"].total_seconds() if item["time_invoke"] is not None else 0)
        response_tokens.append(item["response_tokens"])
        prompt_tokens.append(item["prompt_tokens"])
             
    print("_"*30)
    #print("Model CTX",lls_results["model_ctx"] )
    print("Method Name",lls_results["method_name"] )

    print(f"Start CPU usage: {lls_results["cpu_before_inference"]:.4f}")
    print(f"Start RAM usage: {lls_results["mem_before_inference"]:.4f}")
    print(f"Average RAG time: {sum(time_rag)/len(time_rag):.4f} seconds")
    print(f"Average load file cache time: {sum(time_load_file_cache)/len(time_load_file_cache):.4f} seconds")
    print(f"Average load cache time: {sum(time_load_cache)/len(time_load_cache):.4f} seconds")
    print(f"Average invoke time: {sum(time_invoke)/len(time_invoke):.4f} seconds")
    print(f"Maximum invoke time: {max(time_invoke):.4f} seconds")
    print(f"Average response tokens: {sum(response_tokens)/len(response_tokens):.4f}")
    print(f"Average prompt tokens: {sum(prompt_tokens)/len(prompt_tokens):.4f}")
    print(f"Average CPU usage: {sum(cpu)/len(cpu):.4f}")
    print(f"Average RAM usage: {sum(mem)/len(mem):.4f}")
    print(f"Average execute time: {sum(duration)/len(duration):.4f} seconds")
    print(f"Maximum execute time: {max(duration):.4f} seconds")
    print(f"Tokens per second: {sum(response_tokens)/sum(duration):.4f}")
    print("_"*30)

    result = {"start_cpu": lls_results["cpu_before_inference"], 
              "start_mem": lls_results["mem_before_inference"],
              "cpu_usage": sum(cpu)/len(cpu), 
              "mem_usage": sum(mem)/len(mem), 
              "max_time_usage": max(duration), 
              "time_usage": sum(duration)/len(duration),
              "time_rag": sum(time_rag)/len(time_rag),
              "time_load_file_cache": sum(time_load_file_cache)/len(time_load_file_cache),
              "time_load_cache": sum(time_load_cache)/len(time_load_cache),
              "max_time_invoke": max(time_invoke),
              "time_invoke": sum(time_invoke)/len(time_invoke),
              "response_tokens": sum(response_tokens)/len(response_tokens),
              "prompt_tokens": sum(prompt_tokens)/len(prompt_tokens),
              "tokens_per_second": sum(response_tokens)/sum(duration),
    }
    return result

def average_cache_ram(cache_ram):
    print(f"Cache RAM load files: {cache_ram.read_files:.1f}")
    print(f"Cache RAM get files: {cache_ram.get_files:.1f} ")
    print(f"Cache RAM reject files: {cache_ram.reject_files:.1f}")
    return {
        "read_files": cache_ram.read_files,
        "get_files": cache_ram.get_files,
        "reject_files": cache_ram.reject_files,
    }
    
