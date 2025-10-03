import os
import json
from nanda_adapter import NandaAdapter
from app.agent import run_agent_graph
from app.schemas import StudentProfile


def handle_message(payload: dict) -> dict:
    """
    The bridge between the NANDA Chat and the agent graph.
    It expects a payload with: { "input": { "target_url": "...", "student_profile": {...} } }
    """
    try:
        user_input = payload.get("input", {})
        target_url = user_input.get("target_url")
        student_profile_data = user_input.get("student_profile", {})

        if not target_url:
            return {"ok": False, "error": "Input must contain a 'target_url'."}

        # Run the full agent graph
        final_output = run_agent_graph(
            target_url=target_url,
            student_profile=student_profile_data
        )

        return {"ok": True, "result": final_output}

    except Exception as e:
        # Provide a detailed error message back to the chat
        import traceback
        return {"ok": False, "error": f"An exception occurred: {str(e)}
{traceback.format_exc()}"}

def main():
    """
    Initializes and runs the NANDA adapter for production deployment.
    """
    adapter = NandaAdapter(
        agent_name=os.getenv("AGENT_NAME", "VolunteerScout"),
        domain=os.getenv("DOMAIN_NAME"),
        ssl_cert_path=os.getenv("SSL_FULLCHAIN", "./fullchain.pem"),
        ssl_key_path=os.getenv("SSL_PRIVKEY", "./privkey.pem"),
        handler=handle_message
    )
    print("INFO: Starting NandaAdapter for VolunteerScout...")
    print(f"INFO: Agent Name: {os.getenv('AGENT_NAME', 'VolunteerScout')}")
    print(f"INFO: Domain: {os.getenv('DOMAIN_NAME')}")
    adapter.run() # This blocks and listens for requests

if __name__ == "__main__":
    main()
