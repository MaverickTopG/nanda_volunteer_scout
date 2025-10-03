from pydantic import BaseModel, Field, HttpUrl, EmailStr
from typing import List, Optional, Literal

# --- Agent Inputs ---

class StudentProfile(BaseModel):
    name: str = "A high-school student"
    grade: int = 11
    location: str = "San Francisco Bay Area"
    availability: str = "weekends and after 4 PM on weekdays"
    skills: List[str] = Field(default_factory=list)
    causes: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)

# --- Agent Outputs ---

class OrgContacts(BaseModel):
    email: Optional[EmailStr] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    social: List[HttpUrl] = Field(default_factory=list)

class Opportunity(BaseModel):
    title: str
    summary: str
    requirements: List[str] = Field(default_factory=list)
    commitment: Optional[str] = None
    how_to_apply: Optional[str] = None
    source_url: Optional[HttpUrl] = None

class EmailDraft(BaseModel):
    subject: str
    body: str

class AgentOutput(BaseModel):
    """The final, structured output of the Volunteer Scout agent."""
    org_name: str = Field(..., description="The official name of the organization.")
    org_summary: str = Field(..., description="A brief summary of the organization (<=120 words).")
    org_contacts: OrgContacts
    opportunities: List[Opportunity] = Field(default_factory=list)
    fit_assessment: List[str] = Field(..., description="3 bullet points explaining why this org is a good fit for this student.")
    email_drafts: Optional[dict[Literal["warm_concise", "professional_crisp"], EmailDraft]] = None
    report_path: Optional[str] = Field(None, description="Local path or presigned S3 URL for the generated report.")
    sources: List[HttpUrl] = Field(default_factory=list, description="List of URLs crawled to generate the report.")