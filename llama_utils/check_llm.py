"""
Μικρό εργαλείο ελέγχου: δείχνει τι chat_template περιέχει το GGUF και τι
prompt θα παραχθεί για ένα δείγμα μηνυμάτων -- τρέξε το ΠΡΙΝ βασιστείς
στο auto-detect, ώστε να δεις με τα μάτια σου τα σωστά tags.
"""
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

# ── Pick your model here ──────────────
# model_name = "Qwen3.5-2B.Q4_K_M"
# model_name = "Llama-3.2-3B-Instruct-Q4_K_M"
# model_name = "llama-3.2-1b-instruct-q4_0" 
# model_name = "tinyllama-1.1b-chat-v1.0.Q4_K_M"
# model_name = "Qwen3-0.6B-Q4_K_M"
model_name = "Llama-3.2-1B-Instruct-Q4_K_M"
# ──────────────────────────────────────
model_path = f"/home/giannis/mini_agent/models/{model_name}.gguf"
llm = Llama(model_path=model_path, n_ctx=512, verbose=False)

messages = [
    {"role": "system", "content": "You are a garden assistant."},
    {"role": "user", "content": "Hello"},
]
 
# 1) Δες αν υπάρχει καν chat_template στα metadata του GGUF
template = llm.metadata.get("tokenizer.chat_template")
print("tokenizer.chat_template βρέθηκε:", template is not None)
print(template or "<< ΔΕΝ ΥΠΑΡΧΕΙ ΣΤΟ GGUF -- θα πέσει σε default template >>")
 
# 2) ΑΥΤΟ δείχνει το ΠΡΑΓΜΑΤΙΚΟ prompt string με τα tags -- όχι η απάντηση.
#    Χρησιμοποιεί τον ίδιο formatter που χρησιμοποιεί εσωτερικά το
#    create_chat_completion, αλλά χωρίς να τρέξει το μοντέλο.
if template:
    formatter = Jinja2ChatFormatter(
        template=template,
        eos_token=llm.detokenize([llm.token_eos()]).decode("utf-8", errors="ignore"),
        bos_token=llm.detokenize([llm.token_bos()]).decode("utf-8", errors="ignore"),
        add_generation_prompt=True,
    )
    formatted = formatter(messages=messages)
    print("\n=== ΠΡΑΓΜΑΤΙΚΟ PROMPT (με tags) ===")
    print(formatted.prompt)
    print("=== τέλος prompt ===\n")
 
# 3) Εναλλακτικά/επιπλέον: verbose=True στο Llama() τυπώνει στο stderr
#    το ίδιο prompt τη στιγμή της evaluation -- πιο "raw" επιβεβαίωση.
res = llm.create_chat_completion(messages=messages, max_tokens=1)
print("Απάντηση (μόνο 1 token, απλή επιβεβαίωση ότι δεν έσκασε):")
print(res["choices"][0])
 