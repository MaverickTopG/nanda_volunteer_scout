import os
import json
from langchain.agents import AgentExecutor, create_tool_calling_agent, Tool
from langchain_core.prompts import ChatPromptTemplate
from .tools import (
    deep_fetch_text, 
    extract_org_info, 
    write_outreach_email, 
    save_report_to_file, 
    get_llm
)

# 1. Get the LLM
llm = get_llm()
if not llm:
    raise ImportError("LLM could not be initialized. Please check your API keys.")

# 2. Define the Tools
tools = [
    Tool(
        name="crawl_website_for_content",
        func=deep_fetch_text,
        description="Use this to get all relevant text from a nonprofit's website. The input must be a single, valid URL.",
    ),
    Tool(
        name="extract_structured_information",
        func=extract_org_info,
        description="Use this to extract structured data (mission, contact, opportunities) from website text.",
    ),
    Tool(
        name="draft_personalized_email",
        func=write_outreach_email,
        description="Use this to write a personalized outreach email. The input must be a JSON string of the organization's info.",
    ),
    Tool(
        name="save_final_report",
        func=save_report_to_file,
        description="Use this as your final step. The input must be a single string containing the full, well-formatted markdown report of all findings.",
    ),
]

# 3. Create the Agent Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "You are Volunteer Scout, a hyper-competent AI assistant for a high-school student.\n" 
     "Your goal is to research a nonprofit website and produce a professional outreach email and a summary report.\n" 
     "Follow these steps in order:\n" 
     "1. Your first step is always to use 'crawl_website_for_content' on the URL provided in the user's query.\n" 
     "2. Use 'extract_structured_information' to get the key details from the text.\n" 
     "3. Use the extracted info to 'draft_personalized_email'.\n" 
     "4. Your final action must be to use 'save_final_report'. To do this, first create a single, comprehensive markdown string containing a title, all the extracted information, and the final email draft. Then, call the tool with this single string as the input."
     "Execute the plan from start to finish without asking for permission."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# 4. Create the Agent
agent = create_tool_calling_agent(llm, tools, prompt)

# 5. Create the Agent Executor
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

# 6. Define the main entrypoint
def volunteer_scout(user_query: str) -> dict:
    """Runs the full agentic chain. The user query must contain the URL to start."""
    print(f"--- Starting Agent with Goal: {user_query} ---")
    result = agent_executor.invoke({"input": user_query})
    return {"final_output": result.get('output', "Agent finished with no final output.")}
