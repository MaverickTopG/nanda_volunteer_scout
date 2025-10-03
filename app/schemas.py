from pydantic import BaseModel, HttpUrl, Field
from typing import List, Optional

class Opportunity(BaseModel):
    title: str
    description: str
    how_to_apply: Optional[str] = None

class OrgInfo(BaseModel):
    org_name: Optional[str] = None
    mission_summary: Optional[str] = Field(None, description="A brief summary of the organization's mission or purpose.")
    website: Optional[HttpUrl] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    opportunities: List[Opportunity] = Field(default_factory=list)