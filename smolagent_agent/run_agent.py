"""
run_agent.py
------------
Παράδειγμα εκτέλεσης. Σκέψου το σαν script που τρέχει π.χ. από cron κάθε
λίγα λεπτά στο Raspberry Pi: ξεκινάει, φορτώνει (γρήγορα, από cache) το
system prompt, διαβάζει αισθητήρες, αφήνει τον agent να αποφασίσει και να
καλέσει tools, τυπώνει το τελικό JSON, και τερματίζει.
"""
import json
import pickle
from pathlib import Path

from smolagents import ToolCallingAgent

from llama_model import LlamaCppKVCacheModel
from garden_tools import ALL_TOOLS, _STATE
from final_answer_tool import GardenFinalAnswer

from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from phoenix.otel import register

model_name = "Llama-3.2-3B-Instruct-Q4_K_M"  
# model_name = "Llama-3.2-1B-Instruct-Q4_K_M"  
# model_name = "Qwen3-0.6B-Q4_K_M"
# model_name = "Qwen3.5-2B.Q4_K_M"
MODEL_PATH = f"./models/{model_name}.gguf"
CACHE_PATH = Path(f"./garden_kv_cache_{model_name}.pkl")

POLICY = """\
You are responsible for managing a small garden.
You get humidity, temperature and Day_Night and control the garden with the available tools.

# GARDEN MANAGEMENT POLICY

## Day/Night Rules (take precedence)
- If Day_Night = Night: CLOSE windows. Turn the watering OFF. Never open/activate them.
- If Day_Night = Day: window opening/closing and watering on/off are allowed.

## Windows (day only)
- Hot temperature -> open the windows.
- Normal or Cold temperature -> close the windows.

## Watering (only during the day)
- Low humidity -> activate watering.
- Normal or High humidity -> turn off watering.

First use get_garden_status to read the sensors,
then call the appropriate tools, and finally call final_answer.
"""


def build_agent() -> tuple[ToolCallingAgent, LlamaCppKVCacheModel]:
    tracer_provider = register(project_name="garden-agent")
    SmolagentsInstrumentor().instrument(tracer_provider=tracer_provider)
    
    model = LlamaCppKVCacheModel(
        model_path=MODEL_PATH,
        n_ctx=4096,
        n_batch=512,
        temperature=0.1,   # χαμηλό temperature -> πιο συνεπές tool-calling σε μικρά μοντέλα
        max_tokens=700,
        chat_format=None,  # None -> auto-detect chat template από το GGUF
    )

    try:
        # Πιο πρόσφατες εκδόσεις smolagents δέχονται `instructions`, που
        # μπαίνει μέσα στο auto-χτισμένο system prompt μαζί με τα tools.
        agent = ToolCallingAgent(
            tools=ALL_TOOLS + [GardenFinalAnswer()],
            model=model,
            max_steps=6,
            instructions=POLICY,
        )
    except TypeError:
        # Παλαιότερες εκδόσεις: παράμετρος system_prompt.
        agent = ToolCallingAgent(
            tools=ALL_TOOLS + [GardenFinalAnswer()],
            model=model,
            max_steps=6,
            system_prompt=POLICY + "\n\n{{tool_descriptions}}",
        )
    finally:
        # Προαιρετικό: διασφαλίζει ότι τα τελευταία traces θα σταλούν πριν κλείσει το script
        tracer_provider.force_flush()
        
    # Ο agent είναι αυτός που χτίζει το πλήρες system prompt (πολιτική + tool
    # schemas). Το παίρνουμε ΑΠΟ ΑΥΤΟΝ (όχι χειρόγραφο).
    full_system_prompt = agent.system_prompt if hasattr(agent, "system_prompt") \
        else agent.prompt_templates["system_prompt"]

    # --- KV-cache persistence: αποκλειστικά εδώ, όχι μέσα στο Model. ---
    if CACHE_PATH.exists():
        print(f"[kv-cache] Loading cached state from {CACHE_PATH}")
        with open(CACHE_PATH, "rb") as f:
            state = pickle.load(f)
        model.set_state(state, system_prompt=full_system_prompt)
    else:
        print("[kv-cache] No cache found, evaluating fixed prefix once...")
        model.eval_system_message(full_system_prompt)
        state = model.get_state()
        with open(CACHE_PATH, "wb") as f:
            pickle.dump(state, f)
        print(f"[kv-cache] Saved new state to {CACHE_PATH} "
              f"({model.n_cached_tokens} tokens cached)")

    return agent, model


def read_sensors() -> dict:
    # TODO: αντικατέστησε με πραγματική ανάγνωση GPIO/I2C αισθητήρων.
    _STATE.update({"day_night": "Day", "temperature": "Hot", "humidity": "Low"})
    return dict(_STATE)


def main():
    agent, _ = build_agent()
    sensors = read_sensors()

    task = (
        f"Current sensor status: {json.dumps(sensors, ensure_ascii=False)}."
        f"Apply the garden management policy and give a final answer."
    )

    result = agent.run(task)
    print("\n=== FINAL JSON ===")
    print(result)


if __name__ == "__main__":
    main()
