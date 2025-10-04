import argparse
import json
import os
from dotenv import load_dotenv
from app.agent import run_agent_graph
from app.ops import get_enrollment_url, health_check

def main():
    """Command-line interface for running the Volunteer Scout agent locally."""
    load_dotenv(dotenv_path=os.path.join("nanda_volunteer_scout", "service.env"))

    try:
        health_check()
    except ConnectionError as e:
        print(e)
        return

    get_enrollment_url()

    parser = argparse.ArgumentParser(description="Volunteer Scout CLI")
    parser.add_argument("--url", required=True, help="The target URL of the nonprofit to research.")
    parser.add_argument("--profile", required=True, help="Path to a JSON file containing the student's profile.")
    parser.add_argument("--output", choices=["json", "markdown", "both"], default="both", help="Desired output format.")
    parser.add_argument("--text-input", help="Optional: Fallback text to use if crawling fails.")

    args = parser.parse_args()

    if not os.path.exists(args.profile):
        print(f"Error: Profile file not found at {args.profile}")
        return

    try:
        with open(args.profile, 'r') as f:
            student_profile_data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error: Failed to parse JSON profile at {args.profile}: {e}")
        return
    except Exception as e:
        print(f"Error: Unable to read profile at {args.profile}: {e}")
        return

    print(f"--- Running Volunteer Scout with URL: {args.url} ---")

    try:
        final_output = run_agent_graph(
            target_url=args.url,
            student_profile=student_profile_data,
            output_format=args.output,
            text_input=args.text_input
        )
    except Exception as e:
        import traceback
        print("Error: Agent execution failed.")
        print(traceback.format_exc())
        return

    print("\n--- AGENT EXECUTION COMPLETE ---")

    report_path = final_output.get("report_path")
    if report_path:
        print(f"Report successfully generated at: {report_path}")
    else:
        print("Agent finished, but no report path was generated.")

    print("\nFinal Structured Output:")
    print(json.dumps(final_output, indent=2))

if __name__ == "__main__":
    main()