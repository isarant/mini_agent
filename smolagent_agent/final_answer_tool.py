"""
final_answer_tool.py
---------------------
Αντί να αφήσουμε το LLM να γράψει ελεύθερο κείμενο ως τελική απάντηση,
ορίζουμε ένα δικό μας "final_answer" tool με ΣΥΓΚΕΚΡΙΜΕΝΑ typed arguments.
Επειδή ο ToolCallingAgent γράφει τα tool calls σε JSON, αυτό αναγκάζει
(structurally) το μοντέλο να παράγει ένα JSON αντικείμενο με ακριβώς αυτά
τα πεδία -- είναι ο πιο αξιόπιστος τρόπος να πάρεις "JSON template" έξοδο
από μικρά, λιγότερο υπάκουα μοντέλα.
"""
import json
from smolagents import Tool


class GardenFinalAnswer(Tool):
    name = "final_answer"
    description = (
        "It gives the ultimate structured answer to the state of the garden. "
        "Should ONLY be called after all necessary actions have been performed."
    )
    inputs = {
        "status": {
            "type": "string",
            "description": "Short summary of the status (e.g. 'ok', 'watered', 'ventilated').",
        },
        "window_open": {
            "type": "boolean",
            "description": "Final state of the window after the actions.",
        },
        "watering_on": {
            "type": "boolean",
            "description": "Final state of the watering system after the actions.",
        },
        "reasoning": {
            "type": "string",
            "description": "1-2 sentences explaining the rationale behind the decisions.",
        },
    }
    output_type = "string"

    def forward(self, status: str, window_open: bool, watering_on: bool, reasoning: str) -> str:
        return json.dumps(
            {
                "status": status,
                "window_open": window_open,
                "watering_on": watering_on,
                "reasoning": reasoning,
            },
            ensure_ascii=False,
        )
