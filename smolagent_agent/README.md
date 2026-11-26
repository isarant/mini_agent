# Garden Agent (Raspberry Pi, llama.cpp + smolagents)

## Δομή
- `llama_model.py` — custom `smolagents.Model` πάνω σε `llama_cpp.Llama`, με
  disk-persisted KV-cache (`save_state` / `load_state`) για το σταθερό
  system prompt.
- `garden_tools.py` — τα εργαλεία (`get_garden_status`, `set_window`,
  `set_watering`) με hard-coded guardrails για τη νύχτα.
- `final_answer_tool.py` — custom `final_answer` tool με typed πεδία, ώστε
  η τελική έξοδος να είναι πάντα valid JSON template, όχι ελεύθερο κείμενο.
- `run_agent.py` — wiring + entry point.

## Πώς δουλεύει το KV-cache
1. Πρώτη εκτέλεση: δεν υπάρχει `garden_kv_cache.pkl` → ο κώδικας περνάει το
   πλήρες system prompt (πολιτική + περιγραφές tools, που **χτίζει μόνο του
   το smolagents** από τα docstrings/type hints — δεν το γράφεις εσύ) μέσα
   από το μοντέλο και αποθηκεύει το state.
2. Επόμενες εκτελέσεις (νέο process, π.χ. cron): φορτώνεται το state από το
   δίσκο αντί να ξαναπεραστεί το ίδιο μεγάλο prompt — σημαντική εξοικονόμηση
   χρόνου σε Raspberry Pi.
3. Αν αλλάξεις την πολιτική, τα tools, ή το μοντέλο, διάγραψε το
   `.pkl` ώστε να ξαναχτιστεί.

## Γιατί τα Qwen3-0.6B / Llama-3.2-1B σου βγάζουν ασυναρτησίες
Αυτό είναι αναμενόμενο και όχι bug στη ρύθμισή σου:
- Το tool-calling σε JSON είναι σχετικά απαιτητικό instruction-following task.
  Κάτω από ~1-2B παραμέτρους, ειδικά σε Q4 quantization, τα μοντέλα συχνά
  δεν κρατάνε τη δομή JSON, μπερδεύουν ονόματα ορισμάτων, ή χάνουν το νήμα
  μετά από 2-3 βήματα.
- Το `Llama-3.2-3B-Instruct` είναι ρεαλιστικά το ελάχιστο μέγεθος για
  αξιόπιστο tool-calling σε αυτό το πλαίσιο· το `Qwen3.5-2B` μπορεί να
  δουλέψει αν είναι από τα Qwen builds με explicit function-calling training.

Πρακτικά βήματα βελτίωσης, ανεξαρτήτως μεγέθους μοντέλου:
- **Grammar/JSON-schema constrained decoding**: το `llama_cpp` υποστηρίζει
  `response_format={"type": "json_object"}` ή GBNF grammars στο
  `create_chat_completion`, ώστε η έξοδος να είναι *πάντα* valid JSON —
  εξαλείφει μεγάλο μέρος των ασυναρτησιών σε μικρά μοντέλα.
- Χαμήλωσε `temperature` (0.0–0.2) και μείωσε `max_tokens` — τα μικρά
  μοντέλα «τρελαίνονται» πιο εύκολο όταν παράγουν μεγάλα κείμενα.
- Χρησιμοποίησε `chat_format` που ταιριάζει ακριβώς στο μοντέλο (π.χ. Qwen
  chat template ≠ Llama-3 chat template) — λάθος template είναι από τις πιο
  συχνές αιτίες «σαλάτας».
- Κράτα το `max_steps` του agent χαμηλό (4-6) — όσο περισσότερα βήματα,
  τόσο πιο εύκολο να χαθεί το context σε μικρό μοντέλο.
- Τα **guardrails στα ίδια τα tools** (όπως στο `garden_tools.py`) είναι το
  πιο σημαντικό safety net: ό,τι λάθος κι αν αποφασίσει το LLM, ο κήπος δεν
  μπορεί να καταλήξει σε μη ασφαλή κατάσταση.

## Εγκατάσταση στο Pi
```bash
pip install -r requirements.txt
# Recommended: install llama-cpp-python from source για native CPU optimizations
# CMAKE_ARGS="-DGGML_NATIVE=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

## Σημείωση για την API του smolagents
Το smolagents είναι πειραματικό και η ακριβής υπογραφή του `Model.generate`
/ των παραμέτρων του `ToolCallingAgent` (π.χ. `instructions` vs
`system_prompt`) έχει αλλάξει μεταξύ εκδόσεων. Ο κώδικας εδώ κάνει
try/except για τις δύο πιο συνηθισμένες μορφές, αλλά αν κάτι σκάσει, δες
`smolagents.__version__` και τα docs της συγκεκριμένης έκδοσης.
