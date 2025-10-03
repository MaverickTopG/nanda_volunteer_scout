import os
import json
import re
from typing import Dict, Any
from .schemas import OrgInfo
from .tools import deep_fetch_text
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# --- Tool and Prompt Definitions ---

FETCH_TOOL = RunnableLambda(lambda input_dict: deep_fetch_text(input_dict["url"]))

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", 
     "You are an expert research assistant. Analyze the provided text from a nonprofit's website and extract structured information. "
     "The text may be from multiple pages. Prioritize finding a mission summary and specific volunteer opportunities. "
     "Return JSON ONLY."),
    ("human", 
     "Website text:\n\n{page}\n\nReturn JSON with keys: "
     "org_name, mission_summary, website, email, phone, address, opportunities (list of {{title, description, how_to_apply}}).")
])

WRITE_EMAIL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant who drafts compelling, personalized outreach emails for a high-school student looking to volunteer.\n"
     "- Use the provided organization details to make the email specific and informed.\n"
     "- If a mission summary is available, reference it to show genuine interest (e.g., 'I was inspired by your mission to...').\n"
     "- If a specific volunteer opportunity is listed, mention it by name.\n"
     "- If no specific opportunity is listed, make a general offer to help in any way possible.\n"
     "- Keep the tone proactive, respectful, and concise (under 150 words).\n"
     "- End with placeholders for the student's name and contact info."),
    ("human", "Organization Info:\n\n{org_info}")
])

def get_llm():
    """Initializes and returns the correct language model based on available API keys."""
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
        print(f"INFO: Using OpenAI model ({MODEL_NAME}).")
        return ChatOpenAI(model=MODEL_NAME)
    elif os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")
        print(f"INFO: Using Anthropic model ({ANTHROPIC_MODEL}).")
        return ChatAnthropic(model=ANTHROPIC_MODEL)
    else:
        return None

def _clean_json_string(json_str: str) -> str:
    """Removes markdown code blocks and other artifacts from an LLM's JSON output."""
    # Remove ```json ... ``` markdown
    match = re.search(r"```(json)?(.*)```", json_str, re.DOTALL)
    if match:
        return match.group(2).strip()
    return json_str

def volunteer_scout(url: str) -> Dict[str, Any]:
    """The main agent logic function."""
    llm = get_llm()
    if not llm:
        raise ValueError("API key not found. Please set OPENAI_API_KEY or ANTHROPIC_API_KEY.")

    # Define the chains inside the function
    extract_chain = EXTRACT_PROMPT | llm | StrOutputParser()
    write_email_chain = WRITE_EMAIL_PROMPT | llm | StrOutputParser()

    # 1. Fetch text using the new deep search tool
    page_content = FETCH_TOOL.invoke({"url": url})
    
    # 2. Extract structured information
    raw_json_text = extract_chain.invoke({"page": page_content})
    cleaned_json_text = _clean_json_string(raw_json_text)
    
    try:
        org_data = json.loads(cleaned_json_text)
    except json.JSONDecodeError:
        print(f"WARN: Failed to decode JSON from LLM output:\n{cleaned_json_text}")
        # Fallback for the email if JSON is broken
        org_data = {"org_name": "the organization"} 

    # 3. Generate the personalized email
    email = write_email_chain.invoke({"org_info": json.dumps(org_data, indent=2)})
    
    return {"structured": org_data, "outreach_email": email}