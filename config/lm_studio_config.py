import os
from typing import Dict, Any, Optional

class LMStudioConfig:
    def __init__(self, 
                api_base: str = "http://localhost:1234/v1",
                model_name: Optional[str] = None):
        self.api_base = api_base
        self.model_name = model_name