import os
import json

def load_env(file_path='service.env'):
    """Loads environment variables from a .env file."""
    if not os.path.exists(file_path):
        return
    with open(file_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip())
    print(f"INFO: Successfully loaded environment variables from {file_path}")

# --- Main Test Logic ---

load_env()

from app.agent import volunteer_scout

# The user goal must contain a URL for the agent to start.
# Using the Milo Foundation as the test case.
user_goal = "Research the Milo Foundation using their website https://www.milofoundation.org/ and create a full report with a draft email."

if not (os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
    print("\nERROR: An API key is required to run the agent.")
    print("Please set OPENAI_API_KEY or ANTHROPIC_API_KEY in your service.env file.")
else:
    try:
        result = volunteer_scout(user_goal)
        print("\n--- AGENT EXECUTION COMPLETE ---")
        print("Final Result:")
        print(json.dumps(result, indent=2))

    except Exception as e:
        print(f"\nERROR during agent execution: {e}")
