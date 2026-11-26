"""
garden_tools.py
----------------
smolagents tools για τον κήπο. Το smolagents διαβάζει το docstring +
type hints κάθε tool και ΜΟΝΟ ΤΟΤΕ (dynamically, στο run) φτιάχνει το
τμήμα του system prompt που περιγράφει τα εργαλεία -- όχι εσύ χειροκίνητα.

ΣΗΜΑΝΤΙΚΟ σχεδιαστικό σημείο: τα μικρά μοντέλα (0.6B-1B) συχνά "ξεχνάνε"
ή παραβιάζουν τους κανόνες Day/Night. Γι' αυτό οι σκληροί κανόνες
ασφαλείας (π.χ. ποτέ ανοιχτό παράθυρο τη νύχτα) είναι κωδικοποιημένοι
ΜΕΣΑ στο ίδιο το tool, όχι μόνο στο system prompt. Έτσι, ακόμα κι αν το
LLM αποφασίσει κάτι λάθος, το tool αρνείται να το εκτελέσει.
"""
from smolagents import tool

# --- Mock αισθητήρες / actuators. Αντικατέστησέ τα με GPIO / I2C κλήσεις. ---
_STATE = {
    "day_night": "Day",       # "Day" | "Night"
    "temperature": "Hot",  # "Hot" | "Normal" | "Cold"
    "humidity": "Low",     # "Low" | "Normal" | "High"
    "window_open": False,
    "watering_on": False,
}


@tool
def get_garden_status() -> dict:
    """
    It reads the garden sensors.

    Returns:
        dict: {day_night, temperature, humidity, window_open, watering_on}
    """
    return dict(_STATE)


@tool
def set_window(open: bool) -> str:
    """
   Opens or closes the garden windows.
    Args:
        open: True to open, False to close.

    Returns:
        str: result of action.
    """
    if _STATE["day_night"] == "Night" and open:
        _STATE["window_open"] = False
        return "REFUSED: window opening at night is not allowed. Window remains closed."
    _STATE["window_open"] = open
    return f"OK: window {'open' if open else 'closed'}."


@tool
def set_watering(on: bool) -> str:
    """
   Turns the watering system on or off.

    Args:
        on: True to enable, False to disable.

    Returns:
        str: result of action.
    """
    if _STATE["day_night"] == "Night" and on:
        _STATE["watering_on"] = False
        return "REFUSED: no watering at night. System remains off."
    _STATE["watering_on"] = on
    return f"OK: watering {'on' if on else 'off'}."


ALL_TOOLS = [get_garden_status, set_window, set_watering]
