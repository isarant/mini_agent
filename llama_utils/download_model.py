
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    # repo_id="unsloth/Qwen3-0.6B-GGUF",
    # filename="Qwen3-0.6B-Q4_K_M.gguf",
    # local_dir="./",
    # token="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"
    
    repo_id="unsloth/Llama-3.2-1B-Instruct-GGUF",
    filename="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    local_dir="./",
    token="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"

    
    #repo_id="mukel/Qwen2-0.5B-Instruct-GGUF",
	#filename="Qwen2-0.5B-Instruct-Q4_0.gguf",
    
    # repo_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
    # filename="tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    # local_dir="./",
    # token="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"
    
    # repo_id="google/gemma-3-1b-it-qat-q4_0-gguf",
    # filename='gemma-3-1b-it-q4_0.gguf',
    # local_dir="./evaluate_llms",
    # token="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"

    # repo_id="unsloth/Qwen3-1.7B-GGUF",
    # filename='Qwen3-1.7B-Q4_K_M.gguf',
    # local_dir="./evaluate_llms",
    # token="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"

    #repo_id="rockrxf/Llama-3.2-1B-Instruct-Q4_0-GGUF",
    #filename='llama-3.2-1b-instruct-q4_0.gguf',
    #local_dir="./evaluate_llms",
    #token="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"

    #repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
    #filename='Llama-3.2-3B-Instruct-Q4_K_M.gguf',
    #local_dir="./",
    #token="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"
    
    # repo_id="ragul2607/Qwen3.5-2B-opus-GUFF",
    # filename='Qwen3.5-2B.Q4_K_M.gguf',
    # local_dir="./",
    # token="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"
    
    
)
