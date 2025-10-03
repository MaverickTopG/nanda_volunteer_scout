import httpx
import os
import json
import re
from collections import deque
from urllib.parse import urljoin, urlparse
from urllib import robotparser
from bs4 import BeautifulSoup
from readability import Document
from tenacity import retry, wait_exponential, stop_after_attempt
from json_repair import repair_json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .schemas import AgentOutput, EmailDraft

# --- LLM PROVIDER (centralized) ---
def get_llm(temperature=0.2):
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("MODEL_NAME", "gpt-4o-mini"), temperature=temperature)
    return None

# --- 1. Resilient Crawler --- #
ROBOTS_CACHE = {}
def is_allowed(url: str, user_agent: str) -> bool:
    base_url = urlparse(url).scheme + "://" + urlparse(url).netloc
    robots_url = urljoin(base_url, "/robots.txt")
    if robots_url in ROBOTS_CACHE: rp = ROBOTS_CACHE[robots_url]
    else:
        rp = robotparser.RobotFileParser(); rp.set_url(robots_url)
        try: rp.read(); ROBOTS_CACHE[robots_url] = rp
        except: return True
    return rp.can_fetch(user_agent, url)

@retry(wait=wait_exponential(min=1, max=8), stop=stop_after_attempt(3))
def http_get(url: str, user_agent: str = "VolunteerScout/1.0") -> httpx.Response:
    if not is_allowed(url, user_agent): raise RuntimeError(f"Blocked by robots.txt for {url}")
    with httpx.Client(timeout=15, follow_redirects=True, headers={"User-Agent": user_agent}) as client:
        response = client.get(url); response.raise_for_status(); return response

def crawl_website(start_url: str, max_pages: int = 8, max_depth: int = 2, char_limit: int = 200000) -> dict:
    user_agent = "VolunteerScout/1.0"; queue = deque([(start_url, 0)]); visited = set(); all_text = []; sources = set(); total_chars = 0
    priority_keywords = ['about', 'contact', 'volunteer', 'mission', 'involved', 'program']
    while queue and len(visited) < max_pages:
        url, depth = queue.popleft()
        if url in visited or depth > max_depth: continue
        try:
            response = http_get(url, user_agent); visited.add(url); sources.add(url)
            if 'text/html' not in response.headers.get('content-type', ''): continue
            doc = Document(response.text); text = BeautifulSoup(doc.summary(html_partial=True), "html.parser").get_text(" ", strip=True)
            if total_chars + len(text) > char_limit: text = text[:char_limit - total_chars]; all_text.append(text); break
            all_text.append(text); total_chars += len(text)
            soup = BeautifulSoup(response.text, "html.parser"); base_domain = urlparse(start_url).netloc
            links_to_add = []
            for a_tag in soup.find_all('a', href=True):
                link_url = urljoin(url, a_tag['href'])
                if urlparse(link_url).netloc == base_domain and link_url not in visited:
                    if any(keyword in link_url.lower() for keyword in priority_keywords): links_to_add.insert(0, (link_url, depth + 1))
                    else: links_to_add.append((link_url, depth + 1))
            queue.extend(links_to_add)
        except Exception as e: print(f"WARN: Failed to process {url}: {e}")
    return {"text": "\n\n".join(all_text), "sources": list(sources)}

# --- 2. Structured Extraction --- #
def safe_parse_org_info(raw_llm_output: str) -> dict:
    try:
        repaired = repair_json(raw_llm_output)
        data = AgentOutput.model_validate_json(repaired)
        return data.model_dump()
    except Exception as e:
        return {"error": f"Output validation failed: {e}"}

# --- 3. Email Drafting --- #
def draft_emails(org_info: dict, student_profile: dict) -> dict:
    llm = get_llm(temperature=0.5)
    if not llm: return {"error": "LLM not available."}
    base_prompt = (
        "You are a strategic career advisor... Your task is to draft a hyper-personalized and strategic outreach email.\n"
        "- Analyze the Student's Profile and the Organization's Info.\n"
        "- Connect the student's specific skills to the organization's mission or needs.\n"
        "- Conclude with a clear call to action and placeholders for name/contact."
    )
    warm_prompt = ChatPromptTemplate.from_messages([
        ("system", base_prompt + "\n- The tone should be warm, enthusiastic, and concise (under 130 words)."),
        ("human", "Student Profile:\n{profile}\n\nOrganization Info:\n{org_info}")
    ])
    warm_chain = warm_prompt | llm | StrOutputParser()
    warm_email_body = warm_chain.invoke({"org_info": json.dumps(org_info), "profile": json.dumps(student_profile)})
    crisp_prompt = ChatPromptTemplate.from_messages([
        ("system", base_prompt + "\n- The tone should be professional, direct, and crisp (under 130 words).\n- Add a follow-up one-liner like 'If I don’t hear back, I’ll check in next week.'"),
        ("human", "Student Profile:\n{profile}\n\nOrganization Info:\n{org_info}")
    ])
    crisp_chain = crisp_prompt | llm | StrOutputParser()
    crisp_email_body = crisp_chain.invoke({"org_info": json.dumps(org_info), "profile": json.dumps(student_profile)})
    return {
        "warm_concise": EmailDraft(subject=f"Volunteering Inquiry for {org_info.get('org_name', 'your organization')}", body=warm_email_body).model_dump(),
        "professional_crisp": EmailDraft(subject=f"Inquiry Regarding Volunteer Opportunities at {org_info.get('org_name', 'your organization')}", body=crisp_email_body).model_dump()
    }

# --- 4. Reporting --- #
def assemble_report(output: dict, student_name: str) -> str:
    """Assembles the final markdown report from the agent's output."""
    report = []
    org_name = output.get("org_name", "N/A")
    report.append(f"# {org_name} — Opportunity Brief")
    report.append(f"**Mission:** {output.get('org_summary', 'Not found')}")
    
    contacts = output.get("org_contacts", {})
    report.append("\n## Contacts")
    report.append(f"- **Email:** {contacts.get('email', 'Not found')}")
    report.append(f"- **Phone:** {contacts.get('phone', 'Not found')}")
    
    opportunities = output.get("opportunities", [])
    if opportunities:
        report.append("\n## Opportunities")
        for op in opportunities:
            report.append(f"\n### {op.get('title')}")
            report.append(f"> {op.get('summary')}")
            report.append(f"- **Commitment:** {op.get('commitment', 'N/A')}")
            report.append(f"- **Apply:** {op.get('how_to_apply', 'N/A')}")

    fit = output.get("fit_assessment", [])
    if fit:
        report.append(f"\n## Fit for {student_name}")
        for point in fit:
            report.append(f"- {point}")

    emails = output.get("email_drafts", {})
    if emails:
        report.append("\n## Email Drafts")
        for tone, draft in emails.items():
            report.append(f"\n### Tone: {tone.replace('_', ' ').title()}")
            report.append(f"**Subject:** {draft.get('subject')}")
            report.append("\n---\n")
            report.append(draft.get('body'))
            report.append("\n---")

    sources = output.get("sources", [])
    if sources:
        report.append("\n## Sources")
        for url in sources:
            report.append(f"- {url}")
            
    return "\n".join(report)

def save_report_locally(report_content: str, org_name: str) -> str:
    filename = f"{org_name.replace(' ', '_').replace('/', '_')}_Report.md"
    try:
        with open(filename, 'w') as f: f.write(report_content)
        return os.path.abspath(filename)
    except Exception as e:
        return f"Error saving file: {e}"