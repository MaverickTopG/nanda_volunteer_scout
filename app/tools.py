import httpx, re, os, json
from bs4 import BeautifulSoup
from readability import Document
from urllib.parse import urljoin, urlparse
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- LLM PROVIDER --- #

def get_llm():
    """Initializes and returns the correct language model based on available API keys."""
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
        return ChatOpenAI(model=MODEL_NAME, temperature=0.2) # Lower temperature for more focused output
    elif os.getenv("ANTHROPIC_API_KEY"):
        from langchain_anthropic import ChatAnthropic
        ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")
        return ChatAnthropic(model=ANTHROPIC_MODEL, temperature=0.2)
    return None

# --- TOOL DEFINITIONS --- #

def _get_clean_text(html_content: str) -> str:
    doc = Document(html_content)
    html = doc.summary(html_partial=True)
    text = BeautifulSoup(html, "html.parser").get_text("\n", strip=True)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def deep_fetch_text(url: str, max_links: int = 5) -> str:
    """Fetches text from a URL, finds relevant internal links, and returns all text combined."""
    # ... [implementation is unchanged] ...
    try:
        with httpx.Client(follow_redirects=True, timeout=15, headers={"User-Agent": "VolunteerScout/1.0"}) as client:
            main_response = client.get(url)
            main_response.raise_for_status()
            main_content_html = main_response.text
            all_text = [_get_clean_text(main_content_html)]
            visited_urls = {url}
            soup = BeautifulSoup(main_content_html, "html.parser")
            base_domain = urlparse(url).netloc
            relevant_links = set()
            keywords = ['about', 'contact', 'volunteer', 'mission', 'opportunities', 'careers']
            for a_tag in soup.find_all('a', href=True):
                link_url = a_tag['href']
                if any(keyword in link_url.lower() for keyword in keywords):
                    full_url = urljoin(url, link_url)
                    if urlparse(full_url).netloc == base_domain and full_url not in visited_urls:
                        relevant_links.add(full_url)
            links_to_fetch = list(relevant_links)[:max_links]
            for link in links_to_fetch:
                if link not in visited_urls:
                    try:
                        response = client.get(link)
                        response.raise_for_status()
                        all_text.append(_get_clean_text(response.text))
                        visited_urls.add(link)
                    except httpx.RequestError:
                        pass
        return "\n\n--- PAGE BREAK ---\n\n".join(all_text)
    except httpx.RequestError as e:
        return f"Error fetching {url}: {e}"

def _clean_json_string(json_str: str) -> str:
    match = re.search(r"```(json)?(.*)```", json_str, re.DOTALL)
    if match:
        return match.group(2).strip()
    return json_str

def extract_org_info(website_text: str) -> dict:
    """Analyzes website text to extract structured info about a nonprofit."""
    llm = get_llm()
    if not llm: return {"error": "LLM not available. Check API key."}
    EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
        ("system", "You are an expert research assistant... Return JSON ONLY."),
        ("human", "Website text:\n\n{page}\n\nReturn JSON with keys: org_name, mission_summary, website, email, phone, address, opportunities (list of {{title, description, how_to_apply}}).")
    ])
    extract_chain = EXTRACT_PROMPT | llm | StrOutputParser()
    raw_json_text = extract_chain.invoke({"page": website_text})
    cleaned_json_text = _clean_json_string(raw_json_text)
    try:
        return json.loads(cleaned_json_text)
    except json.JSONDecodeError:
        return {"error": "Failed to decode JSON from LLM output."}

def write_outreach_email(org_info_json: str) -> str:
    """Drafts a professional, personalized outreach email to a nonprofit."""
    llm = get_llm()
    if not llm: return "Error: LLM not available. Check API key."
    WRITE_EMAIL_PROMPT = ChatPromptTemplate.from_messages([
        ("system",
         "You are a career coach assisting a high-school student. Draft a professional and compelling outreach email.\n" 
         "- The tone should be proactive, respectful, and concise (under 150 words).\n" 
         "- Personalize the email by referencing the nonprofit's specific mission statement.\n" 
         "- If a specific volunteer opportunity is mentioned, express direct interest in it. If not, make a proactive general offer to help.\n" 
         "- Conclude with a clear call to action, such as asking for the best person to contact or suggesting a brief chat.\n" 
         "- End with placeholders: [Your Name] and [Your Contact Information]."),
        ("human", "Draft an email based on this information:\n\n{org_info}")
    ])
    write_email_chain = WRITE_EMAIL_PROMPT | llm | StrOutputParser()
    return write_email_chain.invoke({"org_info": org_info_json})

def save_report_to_file(report_content: str) -> str:
    """Saves the provided content to a markdown file. The filename is derived from the content."""
    org_name = "Volunteer_Scout_Report" # Default
    # Try to find the org name in the report itself for a better filename
    match = re.search(r"Organization Name:\s*(.*)", report_content, re.IGNORECASE)
    if match:
        found_name = match.group(1).strip()
        if found_name:
            org_name = found_name.replace(' ', '_').replace('&', 'and')

    filename = f"{org_name}_Report.md"
    try:
        with open(filename, 'w') as f:
            f.write(report_content)
        return f"Successfully saved report to {filename}"
    except Exception as e:
        return f"Error saving file: {e}"