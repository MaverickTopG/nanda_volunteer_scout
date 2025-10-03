"""
Wrap your custom agent with the NANDA adapter so it’s discoverable and chat-able
via NANDA Chat.
"""
import os
import json
from nanda_adapter import NANDA  # Updated import
from app.agent import volunteer_scout

def create_volunteer_scout_improvement():
    """
    Creates the agent logic function for the NANDA adapter.
    This wrapper handles the string-based input/output for the adapter.
    """
    def volunteer_scout_logic(message_text: str) -> str:
        """
        Takes a URL as input from the chat, runs the volunteer_scout agent,
        and returns the result as a JSON string.
        """
        url = message_text.strip()

        # Basic validation to ensure the input is a URL
        if not (url.startswith('http://') or url.startswith('https://')):
            return json.dumps({"error": "Please provide a valid URL starting with http:// or https://"})

        try:
            # Call the main agent logic from agent.py
            result = volunteer_scout(url)
            # Return the structured result as a JSON string
            return json.dumps(result, indent=2)
        except Exception as e:
            # Log the exception for debugging and return an error message
            print(f"Error in volunteer_scout_logic: {e}")
            return json.dumps({"error": str(e)})

    return volunteer_scout_logic

def main():
    """
    Initializes and runs the NANDA adapter for the VolunteerScout agent.
    """
    # Create the agent function that NANDA will call
    my_agent_logic = create_volunteer_scout_improvement()

    # Initialize NANDA with your agent's logic
    nanda = NANDA(my_agent_logic)

    # The new documentation requires ANTHROPIC_API_KEY and DOMAIN_NAME
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    domain = os.getenv("DOMAIN_NAME")

    if not anthropic_key or not domain:
        print("Error: ANTHROPIC_API_KEY and DOMAIN_NAME environment variables are required.")
        return

    # Start the server; this will block and handle requests
    nanda.start_server_api(anthropic_key, domain)

if __name__ == "__main__":
    main()
