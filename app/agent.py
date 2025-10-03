import os
import json
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .tools import crawl_website, safe_parse_org_info, draft_emails, assemble_report, save_report_locally
from .schemas import StudentProfile, AgentOutput

# --- 1. Define Graph State (Corrected) ---

class GraphState(TypedDict):
    """Defines the state that is passed between nodes in the graph."""
    target_url: str
    student_profile: StudentProfile
    output_format: str
    crawled_text: str
    sources: List[str]
    raw_llm_output: str # Added missing key
    agent_output: Optional[AgentOutput] = None
    final_report: Optional[str] = None
    report_path: Optional[str] = None
    error_message: Optional[str] = None

# --- 2. Define Graph Nodes (Corrected) ---

def get_llm(temperature=0.2):
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("MODEL_NAME", "gpt-4o-mini"), temperature=temperature)
    return None

def crawl_node(state: GraphState):
    print("--- CRAWLING ---")
    url = state["target_url"]
    crawl_result = crawl_website(url)
    return {"crawled_text": crawl_result["text"], "sources": crawl_result["sources"]}

def extraction_node(state: GraphState):
    print("--- EXTRACTING --- ")
    llm = get_llm()
    if not llm: return {"error_message": "LLM not configured."}
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert research assistant... Your output must be a single JSON object matching the AgentOutput schema."),
        ("human", "Please extract all information from the following text based on the user's request.\nText: {page_text}\nProfile: {profile}\nSchema: {schema}")
    ])
    extractor = prompt | llm | StrOutputParser()
    raw_output = extractor.invoke({
        "page_text": state["crawled_text"],
        "profile": state["student_profile"].model_dump_json(indent=2),
        "schema": json.dumps(AgentOutput.model_json_schema(), indent=2)
    })
    return {"raw_llm_output": raw_output}

def validation_and_enrichment_node(state: GraphState):
    print("--- VALIDATING & ENRICHING --- ")
    parsed_data = safe_parse_org_info(state["raw_llm_output"])
    if "error" in parsed_data:
        return {"error_message": parsed_data["error"]}
    
    parsed_data['sources'] = state['sources']
    emails = draft_emails(parsed_data, state["student_profile"].model_dump())
    parsed_data['email_drafts'] = emails
    
    return {"agent_output": AgentOutput.model_validate(parsed_data)}

def report_node(state: GraphState):
    print("--- ASSEMBLING REPORT --- ")
    report_content = assemble_report(state["agent_output"].model_dump(), state["student_profile"].name)
    return {"final_report": report_content}

def save_report_node(state: GraphState):
    print("--- SAVING REPORT --- ")
    org_name = state["agent_output"].org_name
    report_path = save_report_locally(state["final_report"], org_name)
    final_output_with_path = state["agent_output"].model_copy()
    final_output_with_path.report_path = report_path
    return {"agent_output": final_output_with_path}

# --- 3. Build the Graph ---

workflow = StateGraph(GraphState)
workflow.add_node("crawl", crawl_node)
workflow.add_node("extract", extraction_node)
workflow.add_node("validate_and_enrich", validation_and_enrichment_node)
workflow.add_node("assemble_report", report_node)
workflow.add_node("save_report", save_report_node)

workflow.set_entry_point("crawl")
workflow.add_edge("crawl", "extract")
workflow.add_edge("extract", "validate_and_enrich")
workflow.add_edge("validate_and_enrich", "assemble_report")
workflow.add_edge("assemble_report", "save_report")
workflow.add_edge("save_report", END)

app = workflow.compile()

# --- 4. Main Entrypoint (Corrected) ---

def run_agent_graph(target_url: str, student_profile: dict, output_format: str = "both") -> dict:
    """Runs the full agent graph and returns the final, validated AgentOutput."""
    load_env()
    inputs = {
        "target_url": target_url,
        "student_profile": StudentProfile.model_validate(student_profile),
        "output_format": output_format
    }
    final_state = app.invoke(inputs)
    if final_state.get("agent_output"):
        return final_state["agent_output"].model_dump()
    else:
        return {"error": final_state.get("error_message", "Unknown error occurred.")}

def load_env(file_path='service.env'):
    if os.path.exists(file_path):
        with open(file_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip())