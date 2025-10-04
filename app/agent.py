
import os
import json
from typing import TypedDict, Annotated, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from .schemas import StudentProfile, AgentOutput
from .tools import (
    crawl_website,
    get_llm,
    safe_parse_org_info,
    normalize_data,
    enrich_agent_output,
    generate_fit_assessment,
    draft_emails,
    assemble_report,
    save_report_locally,
    save_report_to_s3
)
from .config import load_config

# --- Agent State ---
class AgentState(TypedDict):
    target_url: str
    student_profile: StudentProfile
    scraped_data: dict
    structured_data: AgentOutput
    fit_assessment: List[str]
    email_drafts: dict
    report: str
    report_path: str
    output_format: str
    text_input: Optional[str]  # For fallback

# --- Agent Nodes ---

def crawl_node(state: AgentState):
    """Crawls the website and populates scraped_data in the state."""
    print("--- Crawling Website ---")
    config = load_config()
    try:
        scraped_data = crawl_website(
            start_url=state["target_url"],
            max_pages=config.crawl_caps.max_pages,
            max_depth=config.crawl_caps.max_depth,
            char_limit=config.crawl_caps.char_limit,
            timeout=config.timeouts.http_get
        )
    except Exception as e:
        print(f"Crawl failed: {e}")
        scraped_data = {"text": "", "sources": []}
    return {"scraped_data": scraped_data}

def fallback_node(state: AgentState):
    """Handles the case where crawling fails and uses provided text instead."""
    print("--- Crawling Failed, Using Fallback Text ---")
    if not state.get("text_input"):
        raise ValueError("Crawling failed and no fallback text was provided.")
    
    text = state["text_input"]
    scraped_data = {"text": text, "sources": ["user_provided_text"]}
    return {"scraped_data": scraped_data}

def extraction_node(state: AgentState):
    """Extracts structured information from scraped text using an LLM."""
    print("--- Extracting Information ---")
    llm = get_llm()
    if not llm:
        raise ValueError("LLM not available.")

    extraction_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert data extractor. Your goal is to extract structured information from the provided text based on the user's desired JSON schema. For each field, specify a confidence level (High, Medium, or Low)."),
        ("human", "Please extract the information from the following text based on the provided schema.\n\nText:\n{text}\n\nSchema:\n{schema}")
    ])
    
    chain = extraction_prompt | llm

    raw_output = chain.invoke({
        "text": state["scraped_data"]["text"],
        "schema": AgentOutput.model_json_schema()
    })

    structured_data = safe_parse_org_info(raw_output.content)
    structured_data = enrich_agent_output(
        structured_data,
        state["scraped_data"].get("sources", []),
        state["student_profile"],
    )

    return {"structured_data": structured_data}

def normalization_node(state: AgentState):
    """Normalizes the extracted data."""
    print("--- Normalizing Data ---")
    normalized_data = normalize_data(state["structured_data"])
    return {"structured_data": normalized_data}

def fit_assessment_node(state: AgentState):
    """Generates a fit assessment for the student."""
    print("--- Generating Fit Assessment ---")
    fit_assessment = generate_fit_assessment(
        org_info=state["structured_data"].model_dump(mode='json'),
        student_profile=state["student_profile"]
    )
    
    updated_data = state["structured_data"]
    updated_data.fit_assessment = fit_assessment
    
    return {"structured_data": updated_data}

def email_drafting_node(state: AgentState):
    """Drafts outreach emails."""
    print("--- Drafting Emails ---")
    email_drafts = draft_emails(
        org_info=state["structured_data"].model_dump(mode='json'),
        student_profile=state["student_profile"]
    )
    
    updated_data = state["structured_data"]
    updated_data.email_drafts = email_drafts
    
    return {"structured_data": updated_data}

def report_assembly_node(state: AgentState):
    """Assembles the final report and saves it."""
    print("--- Assembling Report ---")
    report_content = assemble_report(
        output=state["structured_data"].model_dump(mode='json'),
        student_name=state["student_profile"]["name"]
    )
    
    org_name = state["structured_data"].org_name
    report_paths = save_report_locally(
        report_content,
        org_name,
        state["structured_data"].model_dump(mode='json')
    )
    report_path = report_paths.get('md', 'No path found')
    
    # Optional: Save to S3
    if os.getenv("S3_BUCKET"):
        s3_url = save_report_to_s3(report_content, org_name)
        if "Error" not in s3_url and "not found" not in s3_url:
            report_path = s3_url

    updated_data = state["structured_data"]
    updated_data.report_path = report_path
    
    return {"report": report_content, "report_path": report_path, "structured_data": updated_data}

def should_fallback(state: AgentState) -> str:
    """Determines whether to use the fallback text input."""
    if not state["scraped_data"]["text"] and state.get("text_input"):
        return "fallback"
    return "extract"

# --- Graph Definition ---
graph = StateGraph(AgentState)
graph.add_node("crawl", crawl_node)
graph.add_node("fallback", fallback_node)
graph.add_node("extract", extraction_node)
graph.add_node("assess_fit", fit_assessment_node)
graph.add_node("draft_emails", email_drafting_node)
graph.add_node("assemble_report", report_assembly_node)

graph.set_entry_point("crawl")
graph.add_conditional_edges(
    "crawl",
    should_fallback,
    {
        "fallback": "fallback",
        "extract": "extract",
    },
)
graph.add_edge("fallback", "extract")
graph.add_node("normalize", normalization_node)
graph.add_edge("extract", "normalize")
graph.add_edge("normalize", "assess_fit")
graph.add_edge("assess_fit", "draft_emails")
graph.add_edge("draft_emails", "assemble_report")
graph.add_edge("assemble_report", END)

app = graph.compile()

def run_agent_graph(target_url: str, student_profile: dict, output_format: str = "both", text_input: Optional[str] = None) -> dict:
    """Runs the Volunteer Scout agent graph."""
    inputs = {
        "target_url": target_url,
        "student_profile": student_profile,
        "output_format": output_format,
        "text_input": text_input
    }
    final_state = app.invoke(inputs)
    return final_state["structured_data"].model_dump(mode='json')
