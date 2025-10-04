import httpx
import os
import json
import re
import boto3
import hashlib
from typing import Optional
from pathlib import Path
from botocore.exceptions import NoCredentialsError
from collections import deque
from urllib.parse import urljoin, urlparse
from urllib import robotparser
from bs4 import BeautifulSoup
from readability import Document
from tenacity import retry, wait_exponential, stop_after_attempt
from json_repair import repair_json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langdetect import detect
import re

from .schemas import AgentOutput, EmailDraft, ContactField, FieldMetadata, SourceLink

# --- LLM PROVIDER (centralized) ---
def get_llm(temperature=0.2):
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv("MODEL_NAME", "gpt-4o-mini"), temperature=temperature)
    return None

def translate_to_english(text: str) -> str:
    """Translates text to English using an LLM."""
    llm = get_llm(temperature=0.1)
    if not llm:
        print("WARN: LLM not available for translation, returning original text.")
        return text

    prompt = ChatPromptTemplate.from_template("Translate the following text to English:\n\n{text}")
    chain = prompt | llm | StrOutputParser()
    
    return chain.invoke({"text": text})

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
def http_get(url: str, user_agent: str = "VolunteerScout/1.0", timeout: int = 15) -> httpx.Response:
    if not is_allowed(url, user_agent): raise RuntimeError(f"Blocked by robots.txt for {url}")
    with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": user_agent}) as client:
        response = client.get(url); response.raise_for_status(); return response

def dedup_paragraphs(text: str, k=8) -> str:
    """Removes duplicate paragraphs using shingle hashing."""
    paras = text.split('\n\n')
    seen = set()
    out = []
    for p in paras:
        if not p.strip(): continue
        sig = hash(tuple(p.split()[:k] + p.split()[-k:]))
        if sig not in seen:
            out.append(p)
            seen.add(sig)
    return "\n\n".join(out)

CACHE_DIR = ".web_cache"
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _canonicalize_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/") or "/"
    return parsed._replace(path=path).geturl()


def _extract_title(html_content: str) -> str:
    soup = BeautifulSoup(html_content, "html.parser")
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
        title = re.sub(r"\s*[-–—]\s*$", "", title)
        return title
    return ""

def crawl_website(start_url: str, max_pages: int = 8, max_depth: int = 2, char_limit: int = 200000, timeout: int = 15) -> dict:
    user_agent = "VolunteerScout/1.0"; queue = deque([(start_url, 0)]); visited = set(); all_text = []; sources: list[dict] = []; total_chars = 0
    priority_keywords = ['about', 'contact', 'volunteer', 'mission', 'involved', 'program']
    
    while queue and len(visited) < max_pages:
        url, depth = queue.popleft()
        canonical_url = _canonicalize_url(url)
        if canonical_url in visited or depth > max_depth: continue
        
        cache_key = hashlib.sha256(canonical_url.encode()).hexdigest()
        cache_path = os.path.join(CACHE_DIR, cache_key)
        
        html_content = None
        if os.path.exists(cache_path):
            with open(cache_path, 'r') as f:
                html_content = f.read()
        else:
            try:
                response = http_get(url, user_agent, timeout=timeout)
                if 'text/html' in response.headers.get('content-type', ''):
                    html_content = response.text
                    with open(cache_path, 'w') as f:
                        f.write(html_content)
            except Exception as e:
                print(f"WARN: Failed to process {url}: {e}")
                continue

        if not html_content:
            continue

        visited.add(canonical_url)
        doc = Document(html_content)
        text = BeautifulSoup(doc.summary(html_partial=True), "html.parser").get_text(" ", strip=True)
        page_title = _extract_title(html_content)
        sources.append({"url": canonical_url, "title": page_title})
        
        try:
            lang = detect(text)
            if lang != 'en':
                print(f"Translating non-English page: {url}")
                text = translate_to_english(text)
        except Exception as e:
            print(f"Language detection failed for {url}: {e}")

        if total_chars + len(text) > char_limit: text = text[:char_limit - total_chars]; all_text.append(text); break
        all_text.append(text); total_chars += len(text)
        
        soup = BeautifulSoup(html_content, "html.parser"); base_domain = urlparse(start_url).netloc
        links_to_add = []
        for a_tag in soup.find_all('a', href=True):
            link_url = urljoin(url, a_tag['href'])
            link_canonical = _canonicalize_url(link_url)
            if urlparse(link_url).netloc == base_domain and link_canonical not in visited:
                if any(keyword in link_canonical.lower() for keyword in priority_keywords): links_to_add.insert(0, (link_canonical, depth + 1)) 
                else: links_to_add.append((link_canonical, depth + 1))
        queue.extend(links_to_add)

    combined_text = "\n\n".join(all_text)
    deduped_text = dedup_paragraphs(combined_text)
    
    unique_sources = []
    seen = set()
    for item in sources:
        url_item = item.get("url")
        if not url_item or url_item in seen:
            continue
        seen.add(url_item)
        unique_sources.append(item)

    return {"text": deduped_text, "sources": unique_sources}

# --- 2. Structured Extraction & Normalization --- #
def safe_parse_org_info(raw_llm_output: str) -> AgentOutput:
    """Convert an LLM JSON string into a validated AgentOutput."""
    try:
        repaired = repair_json(raw_llm_output)
        payload = json.loads(repaired) if isinstance(repaired, str) else repaired
        sources = payload.get('sources')
        if isinstance(sources, list):
            normalized = []
            for item in sources:
                if isinstance(item, str):
                    normalized.append({'url': item})
                elif isinstance(item, dict) and 'url' in item:
                    normalized.append(item)
            payload['sources'] = normalized
        return AgentOutput.model_validate(payload)
    except Exception as exc:  # pragma: no cover - unexpected parse issues
        raise ValueError(f"Output validation failed: {exc}") from exc

def normalize_data(structured_data: AgentOutput) -> AgentOutput:
    """Normalizes extracted data, e.g., emails."""
    if structured_data.org_contacts and structured_data.org_contacts.email and structured_data.org_contacts.email.value:
        structured_data.org_contacts.email.value = structured_data.org_contacts.email.value.lower()
    return structured_data


def _match_source_link(sources: list[SourceLink], keywords: list[str]) -> SourceLink | None:
    lowered = [kw.lower() for kw in keywords]
    for link in sources:
        haystack = ((link.title or "") + " " + str(link.url)).lower()
        if any(keyword in haystack for keyword in lowered):
            return link
    return sources[0] if sources else None


def _normalize_phone_digits(raw: str | None) -> tuple[Optional[str], Optional[str]]:
    if not raw:
        return None, None
    digits = re.sub(r"\D", "", raw)
    if not digits:
        return None, None
    if digits.startswith("1") and len(digits) == 11:
        national = digits[1:]
        e164 = f"+{digits}"
    elif len(digits) == 10:
        national = digits
        e164 = f"+1{digits}"
    else:
        national = digits[-10:] if len(digits) >= 10 else digits
        e164 = f"+{digits}"
    pretty = None
    if national and len(national) == 10:
        pretty = f"({national[:3]}) {national[3:6]}-{national[6:]}"
    return e164, pretty


def enrich_agent_output(structured_data: AgentOutput, sources_info: list[dict], student_profile: dict) -> AgentOutput:
    source_links: list[SourceLink] = []
    for item in sources_info:
        url = item.get("url")
        if not url:
            continue
        title = item.get("title") or None
        if title:
            title = re.sub(r"\s*[-–—]\s*$", "", title.strip())
        try:
            source_links.append(SourceLink(url=url, title=title))
        except Exception:
            continue

    deduped: list[SourceLink] = []
    seen_urls = set()
    for link in source_links:
        key = str(link.url).rstrip("/")
        if key in seen_urls:
            continue
        seen_urls.add(key)
        deduped.append(link)

    structured_data.sources = deduped
    primary_link = deduped[0] if deduped else None

    summary_link = _match_source_link(deduped, ["about", "mission", "story"])
    structured_data.org_summary_meta = FieldMetadata(
        confidence="High" if structured_data.org_summary else "Low",
        source_url=summary_link.url if summary_link else (primary_link.url if primary_link else None),
    )

    contact_link = _match_source_link(deduped, ["contact", "connect", "phone", "call"])
    contacts = structured_data.org_contacts
    if contacts.email is None:
        contacts.email = ContactField(value=None, confidence="Low")
    if contacts.email and not contacts.email.source_url and contact_link:
        contacts.email.source_url = contact_link.url
    if contacts.phone:
        normalized, pretty = _normalize_phone_digits(contacts.phone.value)
        contacts.phone.value = normalized
        contacts.phone.pretty = pretty
        if contact_link and not contacts.phone.source_url:
            contacts.phone.source_url = contact_link.url
        if not contacts.phone.confidence:
            contacts.phone.confidence = "Medium"
    elif contact_link:
        contacts.phone = ContactField(value=None, confidence="Low", source_url=contact_link.url)

    if contacts.address and not contacts.address.source_url:
        address_link = _match_source_link(deduped, ["contact", "visit", "location", "address"]) or contact_link or primary_link
        if address_link:
            contacts.address.source_url = address_link.url

    for opportunity in structured_data.opportunities:
        keywords = [opportunity.title.lower()]
        opportunity_link = _match_source_link(deduped, keywords) or primary_link
        if opportunity_link:
            opportunity.source_url = opportunity_link.url
        meta_payload = {
            'confidence': opportunity.confidence,
            'source_url': opportunity_link.url if opportunity_link else None,
        }
        opportunity.summary_meta = FieldMetadata(**meta_payload)
        opportunity.requirements_meta = FieldMetadata(**meta_payload)
        opportunity.commitment_meta = FieldMetadata(**meta_payload)
        opportunity.how_to_apply_meta = FieldMetadata(**meta_payload)

    return structured_data

# --- 3. Fit Assessment & Email Drafting --- #

def generate_fit_assessment(org_info: dict, student_profile: dict) -> list[str]:
    """Generates three action-oriented bullets with clear metrics."""
    availability = student_profile.get("availability", "weekends").lower()
    if "week" in availability:
        shift_phrase = availability
    else:
        shift_phrase = "weekend"

    bullets = [
        f"Deliver two 3-hour {shift_phrase} shifts to stabilize kennel coverage within 4 weeks.",
        "Boost adoption reach by 25% via a 5-post, 2-reel social campaign.",
    ]

    if any(skill.lower().strip() == "fundraising" for skill in student_profile.get("skills", [])):
        bullets.append("Generate a $500 micro-campaign to replenish supply budgets inside 30 days.")
    else:
        bullets.append("Onboard 3 volunteer buddies to expand coverage by the end of month one.")

    return bullets


def _compose_email_subjects(org_name: str) -> dict[str, str]:
    base = org_name or "Your Organization"
    return {
        "warm_concise": f"Excited to volunteer with {base}",
        "professional_crisp": f"Volunteer support for {base}",
    }


def _compose_email_bodies(org_info: dict, student_profile: dict, tone: str) -> str:
    org_name = org_info.get("org_name", "your organization")
    student_name = student_profile.get("name", "A motivated student")
    grade = student_profile.get("grade")
    grade_phrase = f"an {grade}th-grader" if isinstance(grade, int) else "a student"
    causes = student_profile.get("causes") or []
    causes_phrase = ", ".join(causes[:2]) if causes else "community service"
    availability = student_profile.get("availability", "next week")

    greeting = "Hi" if tone == "warm_concise" else "Dear"
    closing = "Thanks so much!" if tone == "warm_concise" else "Best regards,"
    opening = f"{greeting} {org_name} Team!" if tone == "warm_concise" else f"{greeting} {org_name} Team,"

    offer_line = (
        "I can cover two weekend adoption shifts (3 hours each) and deliver a 2-week social media set "
        "with 5 posts and 2 reels spotlighting priority pets."
    )
    availability_line = "I'm available Wed–Thu 4–6 pm PT or Sat 10–12."
    cta_line = "Could we schedule a quick 15-minute call Wed–Thu 4–6 pm PT or Sat 10–12 to align on the best next step?"

    body_lines = [
        opening,
        "",
        f"My name is {student_name}, {grade_phrase} passionate about {causes_phrase}.",
        offer_line,
        availability_line,
        "I'm ready to help organize a $500 mini-fundraiser to restock supplies within 30 days.",
        cta_line,
        "",
        closing,
        f"{student_name}",
    ]

    return "\n".join(line.rstrip() for line in body_lines if line is not None)


def draft_emails(org_info: dict, student_profile: dict) -> dict:
    """Returns opinionated email drafts with strong offers and CTAs."""
    subjects = _compose_email_subjects(org_info.get("org_name", "Your Organization"))

    warm_body = _compose_email_bodies(org_info, student_profile, "warm_concise")
    professional_body = _compose_email_bodies(org_info, student_profile, "professional_crisp")

    return {
        "warm_concise": EmailDraft(subject=subjects["warm_concise"], body=warm_body),
        "professional_crisp": EmailDraft(subject=subjects["professional_crisp"], body=professional_body),
    }

# --- 4. Reporting --- #
def assemble_report(output: dict, student_name: str) -> str:
    """Assembles the final markdown report from the agent's output."""
    report = []
    org_name = output.get("org_name", "N/A")
    report.append(f"# {org_name} — Opportunity Brief")

    summary_meta = output.get("org_summary_meta") or {}
    if summary_meta.get("confidence") in {"Low", "Medium"}:
        report.append("[⚠] Verify mission data before outreach.")
    mission_line = f"**Mission:** {output.get('org_summary', 'Not found')}"
    if summary_meta.get("confidence"):
        mission_line += f" (Confidence: {summary_meta['confidence']})"
    if summary_meta.get("source_url"):
        mission_line += f" — Source: {summary_meta['source_url']}"
    report.append(mission_line)

    contacts = output.get("org_contacts", {})
    report.append("\n**Contacts**")
    email_field = contacts.get("email") or {}
    if email_field and email_field.get("value"):
        email_value = email_field.get("value")
        email_line = f"- **Email:** {email_value} (Confidence: {email_field.get('confidence', 'N/A')})"
        if email_field.get("source_url"):
            email_line += f" — Source: {email_field['source_url']}"
        report.append(email_line)
    else:
        report.append("- **Email:** Please use phone or site contact form. (Confidence: Low)")
    phone_field = contacts.get("phone") or {}
    if phone_field:
        phone_value = phone_field.get("pretty") or phone_field.get("value") or "Not provided"
        phone_line = f"- **Phone:** {phone_value} (Confidence: {phone_field.get('confidence', 'N/A')})"
        if phone_field.get("source_url"):
            phone_line += f" — Source: {phone_field['source_url']}"
        report.append(phone_line)

    opportunities = output.get("opportunities", [])
    if opportunities:
        report.append("\n**Opportunities**")
        for op in opportunities:
            confidence = op.get("confidence", "N/A")
            report.append(f"\n### {op.get('title')} (Confidence: {confidence})")
            summary_line = f"> {op.get('summary') or 'Details not available.'}"
            if op.get("summary_meta", {}).get("source_url"):
                summary_line += f" (Source: {op['summary_meta']['source_url']})"
            report.append(summary_line)
            commitment_line = f"- **Commitment:** {op.get('commitment', 'N/A')}"
            if op.get("commitment_meta", {}).get("source_url"):
                commitment_line += f" (Source: {op['commitment_meta']['source_url']})"
            report.append(commitment_line)
            apply_line = f"- **Apply:** {op.get('how_to_apply', 'N/A')}"
            if op.get("how_to_apply_meta", {}).get("source_url"):
                apply_line += f" (Source: {op['how_to_apply_meta']['source_url']})"
            report.append(apply_line)

    fit = output.get("fit_assessment", [])
    if fit:
        report.append(f"\n**Fit for {student_name}**")
        for point in fit:
            report.append(f"- {point}")

    emails = output.get("email_drafts", {})
    if emails:
        report.append("\n**Email Drafts**")
        for tone, draft in emails.items():
            if isinstance(draft, dict):
                subject = draft.get("subject", "")
                body = draft.get("body", "")
            else:
                subject = getattr(draft, "subject", "")
                body = getattr(draft, "body", "")
            report.append(f"\n### Tone: {tone.replace('_', ' ').title()}")
            report.append(f"**Subject:** {subject}")
            report.append("\n---\n")
            report.append(body)
            report.append("\n---")

    sources = output.get("sources", [])
    if sources:
        report.append("\n**Sources**")
        for source in sources:
            title = source.get("title") or "Source"
            url = source.get("url")
            report.append(f"- {title}: {url}")

    return "\n".join(report)


def save_report_locally(report_content: str, org_name: str, structured_data: dict) -> dict:
    """Saves the report in Markdown and JSON formats."""
    base_filename = f"{org_name.replace(' ', '_').replace('/', '_')}_Report"
    md_filename = f"{base_filename}.md"
    json_filename = f"{base_filename}.json"
    
    paths = {}
    md_path = OUTPUT_DIR / md_filename
    json_path = OUTPUT_DIR / json_filename
    try:
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        paths['md'] = str(Path('outputs') / md_filename)
    except Exception as e:
        paths['md'] = f"Error saving Markdown file: {e}"

    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(structured_data, f, indent=2)
        paths['json'] = str(Path('outputs') / json_filename)
    except Exception as e:
        paths['json'] = f"Error saving JSON file: {e}"

    return paths

def save_report_to_s3(report_content: str, org_name: str) -> str:
    """Saves the report to S3 and returns a presigned URL."""
    s3_bucket = os.getenv("S3_BUCKET")
    if not s3_bucket:
        return "S3_BUCKET environment variable not set."

    s3_client = boto3.client("s3")
    filename = f"{org_name.replace(' ', '_').replace('/', '_')}_Report.md"
    
    try:
        s3_client.put_object(Bucket=s3_bucket, Key=filename, Body=report_content)
        presigned_url = s3_client.generate_presigned_url(
            'get_object',
            Params={'Bucket': s3_bucket, 'Key': filename},
            ExpiresIn=3600
        )
        return presigned_url
    except NoCredentialsError:
        return "AWS credentials not found."
    except Exception as e:
        return f"Error saving to S3: {e}"
