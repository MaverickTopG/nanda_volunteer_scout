import argparse
import json
import os
from app.agent import run_agent_graph
from app.schemas import StudentProfile

def main():
    """Command-line interface for running the Volunteer Scout agent locally."""
    parser = argparse.ArgumentParser(description="Volunteer Scout CLI")
    parser.add_argument("--url", required=True, help="The target URL of the nonprofit to research.")
    parser.add_argument("--profile", required=True, help="Path to a JSON file containing the student's profile.")
    parser.add_argument("--output", choices=["json", "markdown", "both"], default="both", help="Desired output format.")

    args = parser.parse_args()

    if not os.path.exists(args.profile):
        print(f"Error: Profile file not found at {args.profile}")
        return

    with open(args.profile, 'r') as f:
        student_profile_data = json.load(f)

    print(f"--- Running Volunteer Scout with URL: {args.url} ---")
    
    # Run the agent graph
    final_output = run_agent_graph(
        target_url=args.url,
        student_profile=student_profile_data,
        output_format=args.output
    )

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
