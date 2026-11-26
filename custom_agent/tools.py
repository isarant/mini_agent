from datetime import datetime as dt
from astral import LocationInfo
from astral.sun import sun

city = LocationInfo("Athens", "Greece", "Europe/Athens", 37.98, 23.72)

s = sun(city.observer, date=dt.now().date())

now = dt.now(s["sunrise"].tzinfo)

if s["sunrise"] <= now <= s["sunset"]:
   Day_Night="Day"
else:
    Day_Night="Night"
    Day_Night="Day"

garden_status={
    "Date_Time": dt.now().strftime("%Y-%m-%d %H:%M:%S"),
    "Day_Night": Day_Night,
    "Humidity": "50 - Normal",
    "Temperature": "+25 - Normal",
    "Windows_Status": "Closed",
    "Watering_System": "Off"
}

def open_windows() -> str:
    try:
        if garden_status['Windows_Status'] == "Closed":
            garden_status['Windows_Status'] = "Open"
            return "Windows opened successfully."
        else:
            return "Windows are already open."
    except Exception as e:
        return f"Error retrieving names: {e}"

def close_windows() -> str:
    try:
        if garden_status['Windows_Status'] == "Open":
            garden_status['Windows_Status'] = "Closed"
            return "Windows closed successfully."
        else:
            return "Windows are already closed."
    except Exception as e:
        return f"Error retrieving names: {e}"
    
def send_notification(message: str) -> str:
    try:
        # Simulate sending a notification (e.g., email, SMS, etc.)
        # In a real implementation, you would integrate with a notification service.
        return f"Notification sent: {message}"
    except Exception as e:
        return f"Error sending notification: {e}"

def watering_system_on() -> str:
    try:
        if garden_status['Watering_System'] == "Off":
            garden_status['Watering_System'] = "On"
            return "Watering system turned on."
        else:
            return "Watering system is already on."
    except Exception as e:
        return f"Error turning on watering system: {e}"
    
def watering_system_off() -> str:
    try:
        if garden_status['Watering_System'] == "On":
            garden_status['Watering_System'] = "Off"
            return "Watering system turned off."
        else:
            return "Watering system is already off."
    except Exception as e:
        return f"Error turning off watering system: {e}"
    

def retrieve_garden_status() -> str:
    try:
        return f"Current Garden Status: {garden_status}"
    except Exception as e:
        return f"Error retrieving garden status: {e}"   

def current_date_time() -> str:
    return dt.now().strftime("%Y-%m-%d %H:%M:%S")


TOOLS = {
    "current_date_time": {
        "fn": current_date_time,
        "description": "Get the current date and  time.",
        "parameters": {}
    },
   
    "open_windows": {
        "fn": open_windows,
        "description": "Open the windows in the garden to improve ventilation.",
        "parameters": {}
    },
    
     "close_windows": {
        "fn": close_windows,
        "description": "Close the windows in the garden to reduce ventilation.",
        "parameters": {}
    },
    
    # "send_notification": {
    #     "fn": send_notification,
    #     "description": "Send a notification.",
    #     "parameters": {
    #         "message": "string - the message to send"
    #     }
    # },
    
    "watering_system_on": {
        "fn": watering_system_on,
        "description": "Turn on the watering system.",
        "parameters": {}
    },
    
    "watering_system_off": {
        "fn": watering_system_off,
        "description": "Turn off the watering system.",
        "parameters": {}
    },

    "retrieve_garden_status": {
        "fn": retrieve_garden_status,
        "description": "Retrieve the current status of the garden.",
       "parameters": {}    
    }   
    
}


def build_tools_description() -> str:
    lines = []
    lines.append(f"<tools>\n")
    id = 0
    for name, meta in TOOLS.items():
        lines.append("{")
        id += 1
        lines.append(f"'id': {id},")
        lines.append(f"'name': '{name}',")
        lines.append(f"'description': '{meta['description']}',")
        if meta["parameters"]:
            lines.append("'parameters':")
            lines.append("{")
            for param, p_type in meta["parameters"].items():
                lines.append(f"  {param}: {p_type},")
                
            lines.append("}")
        else:
            lines.append("'parameters':{}")
        lines.append("},\n")
    lines.append(f"</tools>\n")
    return "\n".join(lines)


    
    