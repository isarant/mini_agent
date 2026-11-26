"""
llama_model.py
--------------
smolagents.Model υλοποίηση πάνω από llama-cpp-python, με KV-cache που
αποθηκεύεται στο δίσκο. Η ιδέα:

  1. Το system prompt του agent (πολιτική κήπου + περιγραφές tools που
     φτιάχνει μόνο του το smolagents) είναι ΣΤΑΘΕΡΟ ανάμεσα σε εκτελέσεις.
  2. Την πρώτη φορά που τρέχει το script στο Raspberry Pi, περνάμε αυτό το
     prefix μέσα από το μοντέλο (eval_system_message), και το main
     αποθηκεύει το state του KV-cache (get_state -> pickle) σε αρχείο.
  3. Σε κάθε επόμενη εκτέλεση του process, αντί να ξαναπεράσουμε το ίδιο
     μεγάλο system prompt token-by-token (αργό σε Raspberry Pi), το main
     φορτώνει το pickle και καλεί set_state() ώστε να ξεκινήσουμε
     κατευθείαν από εκεί.

Το ΠΟΤΕ/ΠΟΥ αποθηκεύεται το pickle αποφασίζεται στο main (run_agent.py),
όχι εδώ -- αυτή η κλάση απλά εκθέτει eval_system_message/get_state/set_state.

Προσοχή: save_state/load_state αφορούν persistence *ανάμεσα σε processes*.
Μέσα στο ΙΔΙΟ process, το llama_cpp.Llama object κάνει ήδη automatic prefix
caching -- αν καλείς το ίδιο llm() ξανά και ξανά με prompt που ξεκινάει με
το ίδιο prefix, δεν ξαναϋπολογίζει ό,τι έχει ήδη δει.
"""
import os
from typing import List, Optional

from llama_cpp import Llama
from regex import template
from smolagents import Model, ChatMessage
from smolagents.models import MessageRole
from llama_cpp.llama_chat_format import Jinja2ChatFormatter


class LlamaCppKVCacheModel(Model):
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_batch: int = 512,
        n_threads: Optional[int] = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        chat_format: Optional[str] = None,  # None -> auto-detect από το GGUF metadata
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.temperature = temperature
        self.max_tokens = max_tokens

        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_threads=n_threads or max(1, (os.cpu_count() or 4) - 2),
            chat_format=chat_format,
            chat_template_kwargs={"enable_thinking": False},  # δες σημείωση παρακάτω
            verbose=False,
        )
        self._system_message: Optional[dict] = None

    def formate_message(self,messages: List[dict]) -> None:
        template = self.llm.metadata.get("tokenizer.chat_template")
        print("tokenizer.chat_template βρέθηκε:", template is not None)
        print(template or "<< ΔΕΝ ΥΠΑΡΧΕΙ ΣΤΟ GGUF -- θα πέσει σε default template >>")
 
        if template:
            formatter = Jinja2ChatFormatter(
                template=template,
                eos_token=self.llm.detokenize([self.llm.token_eos()]).decode("utf-8", errors="ignore"),
                bos_token=self.llm.detokenize([self.llm.token_bos()]).decode("utf-8", errors="ignore"),
                add_generation_prompt=True,
            )
            formatted = formatter(messages=messages)
            print("\n=== ΠΡΑΓΜΑΤΙΚΟ PROMPT (με tags) ===")
            print(formatted.prompt)
            print("=== τέλος prompt ===\n")
    
    def eval_system_message(self, system_prompt: str) -> None:
        """
       It passes the system prompt through the model (with the correct chat
        template, via create_chat_completion) to fill the KV-cache.
        It is called when there is NO already saved state to load.
        """
        self._system_message = {"role": "system", "content": system_prompt}
        self.llm.reset()
        # max_tokens=1: δεν μας νοιάζει η γέννηση κειμένου εδώ, μόνο ότι το
        # system message περάσει σωστά templated μέσα από το context.
        print(self._system_message)
        print(f'{self.formate_message(messages=[self._system_message])}')
        self.llm.create_chat_completion(messages=[self._system_message], max_tokens=1)

    def get_state(self):
        """Returns the current KV-cache state (llama_cpp.llama.LlamaState)."""
        return self.llm.save_state()

    def set_state(self, state, system_prompt: str) -> None:
        """
        Loads previously saved KV-cache state.
        You must ALWAYS provide the SAME system_prompt that was used
        when the save_state was made, because it is needed in generate() to
        correctly build the message list on each call.
        """
        self.llm.load_state(state)
        self._system_message = {"role": "system", "content": system_prompt}

    @property
    def n_cached_tokens(self) -> int:
        return self.llm.n_tokens

    # ------------------------------------------------------------------
    # Βήμα 2: το interface που περιμένει το smolagents.
    # generate(messages, stop_sequences) -> object με .content
    # ------------------------------------------------------------------
    def generate(
        self,
        messages: List[dict],
        stop_sequences: Optional[List[str]] = None,
        **kwargs,
    ) -> ChatMessage:
        # Στέλνουμε ΠΑΝΤΑ το system message μαζί με τα υπόλοιπα -- το
        # llama-cpp-python κάνει ήδη automatic longest-common-prefix
        # matching μέσα στο ίδιο Llama object: αν το system μέρος ταιριάζει
        # με ό,τι ήδη υπάρχει στο cache (είτε από αυτό το process, είτε
        # γιατί μόλις κάναμε load_state()), δεν ξαναϋπολογίζεται· μόνο το
        # νέο suffix (user turn, tool results κ.λπ.) περνάει από forward pass.
        rest = [m for m in self._to_llama_messages(messages) if not "system" in m["role"].lower()]
        chat_messages = [self._system_message] + rest
        # for m in chat_messages: 
        #     print(m)
        print('*'*100)
        output = self.llm.create_chat_completion(
            messages=chat_messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=stop_sequences or [],
        )
        
        raw_text = output["choices"][0]["message"]["content"] or ""
        text = self._strip_thinking(raw_text)
        # print(text)
        return ChatMessage(role=MessageRole.ASSISTANT, content=text)

    @staticmethod
    def _strip_thinking(text: str) -> str:
        """
        Qwen3/3.5 models first generate a <think>...</think> block before
        the actual content (tool call JSON or final response).
        The ToolCallingAgent expects plain JSON, so we strip it here before
        it reaches the parser. If you want to keep the reasoning for debugging,
        log it here before throwing it away.
        """
        if "<think>" in text:
            text = text.split("<think>", 1)[1]
        # Αν το closing tag λείπει (π.χ. κόπηκε λόγω max_tokens), κρατάμε ό,τι
        # είναι μετά, αλλιώς επιστρέφουμε ό,τι μείνει μετά το τελευταίο </think>.
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        return text.strip()
 
    _ROLE_MAP = {
        "system": "system",
        "user": "user",
        "assistant": "assistant",
        "tool-call": "assistant",   # περιγραφή της ενέργειας -> μέρος του assistant turn
        "tool-response": "tool",    # το αποτέλεσμα του tool -> κανονικό "tool" role
    }

    @staticmethod
    def _to_llama_messages(messages: List[dict]) -> List[dict]:
        out = []
        for m in messages:
           
            role = m["role"] if isinstance(m, dict) else m.role
            #if role == MessageRole.ASSISTANT or role == MessageRole.TOOL_CALL:
            #    continue
            content = m["content"] if isinstance(m, dict) else m.content
            if isinstance(content, list):  # smolagents μερικές φορές στέλνει content blocks
                content = "\n".join(
                    c.get("text", "") if isinstance(c, dict) else str(c) for c in content
                )
            #out.append({"role": role, "content": content})
            role_value = role.value if hasattr(role, "value") else str(role)
            mapped_role = LlamaCppKVCacheModel._ROLE_MAP.get(role_value, role_value)
            out.append({"role": mapped_role, "content": content})
        return out
