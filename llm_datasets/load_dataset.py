from datasets import load_dataset
import random
import numpy as np
def load_squad(rec_num=None):
    squad = load_dataset("squad", split="validation")
    # max 10570 records
    squad = squad.shuffle(seed=42)
    if rec_num is not None:
        squad = squad.select(range(min(rec_num, len(squad))))  # Περιορισμός μεγέθους
    print("squad size: ",len(squad))
    dataset = []
    #squad.shuffle()
    for i,example in enumerate(squad):
        dataset.append({
        "user_input": example["question"],
            "retrieved_contexts": [example["context"]],
            "response": "",  # η απάντηση από το μοντέλο
            "reference": example["answers"]["text"][0] if example["answers"]["text"] else "",
        })
       
    return dataset

def load_triviaqa():
    triviaqa = load_dataset("trivia_qa", "rc")
    #squad = squad.select(range(min(500, len(squad))))  # Περιορισμός μεγέθους

    dataset = []
    #squad.shuffle()
    max_context = 0
    for i,example in enumerate(triviaqa["validation"]):
        ful_context =" "
        for context in example["entity_pages"]["wiki_context"]:
            ful_context += " " + context
        if max_context < len(ful_context.split(" ")):
            max_context = len(ful_context.split(" "))
        dataset.append({
        "user_input": example["question"],
            "retrieved_contexts": ful_context,
            "response": "",  # η απάντηση από το μοντέλο
            "reference": example["answer"]["value"] if example["answer"]["value"] else "",
        })
    print(i)
    print(max_context)
    return dataset

def load_hotpotqa(No_cold_sentences=1, max_context=900):
    hotpotqa = load_dataset("hotpot_qa", "distractor")
    dataset = []
    all_cold_contexts=[]
    for i,example in enumerate(hotpotqa["validation"]):
        ful_context =""
        num_no_cold_sentences = No_cold_sentences
        for x in range(len(example["context"]["title"])): 
                if example["context"]["title"][x] in example["supporting_facts"]["title"]:
                    ful_context +=  " ".join(example["context"]["sentences"][x]) + "\n"
                    for ss in example["context"]["sentences"][x]:
                         all_cold_contexts.append(ss)

        for x in range(len(example["context"]["title"])): 
            if num_no_cold_sentences > 0 :
                if not example["context"]["title"][x] in example["supporting_facts"]["title"]:
                    ful_context += " " + " ".join(example["context"]["sentences"][x]) + "\n"
                    num_no_cold_sentences -= 1
            else:
                break
        ful_context =ful_context.split(" ")[:max_context]
        ful_context = " ".join(ful_context)
        if max_context < len(ful_context.split(" ")):
            max_context = len(ful_context.split(" "))
        dataset.append({
        "user_input": example["question"],
            "retrieved_contexts": ful_context,
            "response": "",  # η απάντηση από το μοντέλο
            "reference": example["answer"] if example["answer"] else "",
        })
    all_cold_contexts=np.array(all_cold_contexts)
    print(all_cold_contexts.shape)
    all_cold_contexts=np.unique(all_cold_contexts)
    print(all_cold_contexts.shape)
    
    astr="\n".join(all_cold_contexts)
    print(len(astr.split(" ")))
    print(i+1)
    print(max_context)
    return dataset,all_cold_contexts


def load_QuALITY(rec_num=None,options=True):
    
    dataset_QuALITY = load_dataset("tasksource/QuALITY")
    print("dataset_QuALITY size: ",len(dataset_QuALITY))
    dataset_QuALITY = dataset_QuALITY["validation"]
    if rec_num is not None:
        dataset_QuALITY = dataset_QuALITY.select(range(min(rec_num, len(dataset_QuALITY))))
    
    dataset_QuALITY_articles = dataset_QuALITY.unique('article')
    dataset_QuALITY = dataset_QuALITY.shuffle(seed=42)
    for i in range(len(dataset_QuALITY_articles)):
        dataset_QuALITY_articles[i] = dataset_QuALITY_articles[i].strip()
        dataset_QuALITY_articles[i] = dataset_QuALITY_articles[i].replace("\n", " ") 

    dataset = []
    #squad.shuffle()
    for i,example in enumerate(dataset_QuALITY):
        if options:
            user_input=f"{example['question']} \n\nOptions:\n"
            for idex,option in enumerate(example["options"]):
                user_input += f"- {option}\n" 
        else:    
            user_input = example["question"]
        retrieved_contexts =  " ".join([example["article"]])
        retrieved_contexts = retrieved_contexts.strip()
        retrieved_contexts = retrieved_contexts.replace("\n", " ")  
        dataset.append({
        "user_input": user_input,
            "retrieved_contexts": retrieved_contexts,
            "response": "",  # η απάντηση από το μοντέλο
            "reference": example["options"][int(example["gold_label"])-1],
        })
    print("dataset size: ",len(dataset))
    print("dataset_QuALITY_articles size: ",len(dataset_QuALITY_articles))
    maxa=0
    for a in dataset_QuALITY_articles:

        if len(a.split(" ")) > maxa:
            maxa = len(a.split(" "))
    print(maxa)
    return dataset,dataset_QuALITY_articles



if __name__ == "__main__":
    dataset = load_squad(10)
    print(dataset[0])
