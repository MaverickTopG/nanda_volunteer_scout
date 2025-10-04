from pydantic import BaseModel, Field
from typing import Optional
import os
import yaml

class ModelKeys(BaseModel):
    openai: Optional[str] = None
    anthropic: Optional[str] = None

class CrawlCaps(BaseModel):
    max_pages: int = 8
    max_depth: int = 2
    char_limit: int = 200000

class Timeouts(BaseModel):
    http_get: int = 15

class Config(BaseModel):
    model_keys: ModelKeys = Field(default_factory=ModelKeys)
    crawl_caps: CrawlCaps = Field(default_factory=CrawlCaps)
    timeouts: Timeouts = Field(default_factory=Timeouts)

def load_config(path: str = "config.yaml") -> Config:
    if not os.path.exists(path):
        return Config()
    with open(path, 'r') as f:
        config_data = yaml.safe_load(f)
    return Config.model_validate(config_data)
