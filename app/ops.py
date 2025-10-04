import json
import os
import socket
from .config import load_config

ENROLLMENT_FILE = "enrollment.json"

def get_enrollment_url() -> str:
    if not os.path.exists(ENROLLMENT_FILE):
        # Create a default enrollment file if it doesn't exist
        default_url = "https://nanda.charity/enroll/default-volunteer"
        with open(ENROLLMENT_FILE, "w") as f:
            json.dump({"enrollment_url": default_url}, f)
        print(f"[ENROLLED] Created default enrollment file. URL: {default_url}")
        return default_url

    with open(ENROLLMENT_FILE, "r") as f:
        data = json.load(f)
        url = data.get("enrollment_url")
        if not url:
            raise ValueError("enrollment_url not found in enrollment.json")
        print(f"[ENROLLED] URL: {url}")
        return url

def health_check():
    """
    Checks for API keys and network connectivity.
    Logs "HEALTH: OK" or raises an error.
    """
    print("--- Running Health Check ---")
    config = load_config()
    
    # Check for at least one API key
    if not config.model_keys.openai and not config.model_keys.anthropic:
        raise ConnectionError("HEALTH: FAIL - No API keys found in config.yaml.")

    # Check for DNS resolution
    try:
        socket.gethostbyname("google.com")
    except socket.gaierror:
        raise ConnectionError("HEALTH: FAIL - DNS resolution failed. Check network connectivity.")

    print("HEALTH: OK")