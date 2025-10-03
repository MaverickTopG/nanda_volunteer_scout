import os
import json
from app.agent import volunteer_scout
from app.tools import deep_fetch_text

def load_env(file_path='service.env'):
    """Loads environment variables from a .env file."""
    if not os.path.exists(file_path):
        print(f"INFO: {file_path} not found. Relying on shell environment variables.")
        return
    try:
        with open(file_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip())
        print(f"INFO: Successfully loaded environment variables from {file_path}")
    except Exception as e:
        print(f"ERROR: Failed to load {file_path}: {e}")

# --- Main Test Logic ---

# Load variables from service.env
load_env()

# The URL you want to test
test_url = "https://www.volunteermatch.org/" # Example URL

# Check if an API key is available after loading the .env file
if not (os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
    print("\n--- RUNNING IN OFFLINE MODE ---")
    print("WARNING: No API key found in environment or service.env.")
    print("Testing URL fetching and content cleaning only.")
    try:
        page_content = deep_fetch_text(test_url)
        print(f"\nSuccessfully fetched and cleaned content from {test_url}:")
        print(page_content[:500] + "...") # Print first 500 chars
    except Exception as e:
        print(f"\nERROR during offline test: {e}")
else:
    print("\n--- RUNNING AGENT WITH API KEY ---")
    try:
        # Call the agent function directly
        result = volunteer_scout(test_url)
        # Print the results
        print("\nAgent finished successfully. Result:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"\nERROR during agent execution: {e}")