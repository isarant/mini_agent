import logging

# ─────────────────────────────────────────
#  PROMPT FORMATTING  (model-aware)
# ─────────────────────────────────────────
#
#  Every public function accepts a `model` parameter (the raw model-name
#  string, e.g. "Llama-3.2-3B-Instruct-Q4_K_M" or "Qwen3.5-2B.Q4_K_M").
#  detect_model_family() maps it to a template family, and the appropriate
#  private helper builds the correctly-tokenised block.
#
#  LLaMA-3  template tokens
#  ─────────────────────────
#  <|begin_of_text|>                         – document start (system only)
#  <|start_header_id|>{role}<|end_header_id|>\n\n  – role header
#  <|eot_id|>                                – end of turn
#
#  Qwen-3.5  template tokens  (ChatML variant)
#  ─────────────────────────────────────────────
#  <|im_start|>{role}\n                      – role header
#  <|im_end|>\n                              – end of turn
#  <think>\n</think>\n\n                     – empty reasoning block placed
#                                              before every assistant reply to
#                                              suppress chain-of-thought and
#                                              drive straight to JSON output.
# ─────────────────────────────────────────
class Llama3_syntax():
    # ── LLaMA-3 helpers ──────────────────────
    def __init__(self, logger: logging.Logger):
        self.logger = logger
   
    def system_block(self, system_prompt: str) -> str:
        results = (
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n\n"
            f"{system_prompt}"
            "<|eot_id|>"
        )
        self.logger.info(f"{results}")
        return results


    def user_block(self, content: str) -> str:
        results = (
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{content}"
            "<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            #"{"
        )
        self.logger.info(f"{results}")
        return results
    
    def assistant_block(self, content: str) -> str:
        
        results =  (
            f"{content}"
            "<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            #"{"
        )
        self.logger.info(f"{results}")
        return results



    def tool_result_block(self, result: str) -> str:
        results = (
            "<|start_header_id|>tool<|end_header_id|>\n\n"
            f"{result}"
            "<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            #"{"
        )
        self.logger.info(f"{results}")
        return results
    
    
    def tools_results_block(self, results: list) -> list:
        ret_results = []
        for tool_result in results:
            ret_results.append("<|start_header_id|>tool<|end_header_id|>\n\n")
            #ret_results.append(f"tool id : {tool_result.get("id", "")}\n")
            ret_results.append(f"Tool name: {tool_result.get('tool_name', '')}\n")
            ret_results.append(f"Tool response: {tool_result.get('result', '')}\n")
        ret_results.append("<|eot_id|>\n")
        ret_results.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        self.logger.info(f"{ret_results}")
        return ret_results

class Qwen35_syntax():
    # ── Qwen-3.5 helpers ─────────────────────
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def system_block(self,system_prompt: str) -> str:
        results = (
            "<|im_start|>system\n"
            f"{system_prompt}"
            "<|im_end|>\n"
        )
        self.logger.info(f"{results}")
        return results

    def user_block(self, content: str) -> str:
        results =  (
            "<|im_start|>user\n"
            f"{content}"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        # "<think>\n</think>\n\n"   # suppress reasoning → go straight to JSON
        # "{"
        )
        self.logger.info(f"{results}")
        return results


    def assistant_block(self, content: str) -> str:
        results = (
            f"{content}"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            #"<think>\n</think>\n\n"
            #"{"
        )
        self.logger.info(f"{results}")
        return results


    def tool_result_block(self, result: str) -> str:
        # Qwen-3.5's template wraps tool results inside a user turn using
        # <tool_response> tags (matching its native multi-step tool format).
        results = (
           "<|im_start|>user\n"
            "<tool_response>\n"
            f"{result}"
            "\n</tool_response>"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            #"<think>\n</think>\n\n"
            #"{"
        )
        self.logger.info(f"{results}")
        return results
     
    def tools_results_block(self, results: list) -> list:
        # Qwen-3.5's template wraps tool results inside a user turn using
        # <tool_response> tags (matching its native multi-step tool format).
        ret_results = ["<|im_start|>user\n"]
        #ret_results =[]
        for tool_result in results:
            #ret_results.append(f"<tool_response id={tool_result.get('id', '')}>\n")
            ret_results.append(f"<tool_response>\n")
            #ret_results.append(f"{tool_result.get('result', '')}")
            ret_results.append(f"Tool name: {tool_result.get('tool_name', '')}\n")
            ret_results.append(f"Tool response: {tool_result.get('result', '')}\n")
            ret_results.append("\n</tool_response>")
        ret_results.append("<|im_end|>\n")
        ret_results.append("<|im_start|>assistant\n")
        self.logger.info(f"{ret_results}")
        return ret_results

    
class ChatML():
    """A simple ChatML wrapper for LLaMA-3 and Qwen-3.5."""

    def __init__(self, model: str, logger: logging.Logger):
        self.model = model
        self.logger = logger
        self.family = self.__detect_model_family(model)
        if self.family == "llama3":
            self.__class_syntax__ = Llama3_syntax(self.logger)
        if self.family == "qwen35":
            self.__class_syntax__ = Qwen35_syntax(self.logger)

# ─────────────────────────────────────────
#  MODEL FAMILIES
#  Add new model name substrings here to
#  route them to the correct template.
# ─────────────────────────────────────────

    def __detect_model_family(self,model_name: str) -> str:
        
        """
        Infer the prompt-template family from the model name string.

        Supported families
        ──────────────────
        "llama3"  – LLaMA-3.x Instruct
                    tokens: <|begin_of_text|> / <|start_header_id|> / <|eot_id|>
        "qwen35"  – Qwen 3.5 (ChatML variant with <think> reasoning block)
                    tokens: <|im_start|> / <|im_end|>

        Raises ValueError for unrecognised names so you notice immediately
        rather than silently getting garbled output.
        """
        name = model_name.lower()
        if "llama-3" in name.lower() or "llama3" in name.lower():
            return "llama3"
        if "tinyllama" in name.lower() :
            return "llama3"
        if "qwen3.5" in name.lower() or "qwen35" in name.lower():
            return "qwen35"
        if "qwen3" in name.lower() :
            return "qwen35"
        raise ValueError(
            f"Unknown model family for '{model_name}'. "
            "Add a detection rule in detect_model_family()."
        )
    
    # ── Public API ───────────────────────────

    def format_system_block(self,system_prompt: str, model: str) -> str:
        """Return the correctly-tokenised system block for *model*."""
        return  self.__class_syntax__.system_block(system_prompt)

    def format_user_block(self,content: str, model: str) -> str:
        """Wrap a user turn and open the assistant reply for *model*."""
        return self.__class_syntax__.user_block(content)

    def format_assistant_block(self,content: str, model: str) -> str:
        """Close a completed assistant turn and open the next one for *model*."""
        return self.__class_syntax__.assistant_block(content)

    def format_tool_result_block(self,result: str, model: str) -> str:
        """Inject a tool result and reopen the assistant turn for *model*."""
        return self.__class_syntax__.tool_result_block(result)
    
    def format_tools_results_block(self,results: list, model: str) -> str:
        """Inject a tool result and reopen the assistant turn for *model*."""
        return "".join(self.__class_syntax__.tools_results_block(results))
