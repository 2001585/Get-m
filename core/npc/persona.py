from typing import Dict, Any

class Persona:
    def __init__(self, name: str, traits: Dict[str, Any], background: str):
        self.name = name
        self.traits = traits
        self.background = background
    
    def get_persona_description(self) -> str:
        """페르소나 설명 반환"""
        traits_str = ", ".join(f"{k}: {v}" for k, v in self.traits.items())
        
        return f"""
        Character Name: {self.name}
        
        Traits:
        {traits_str}
        
        Background:
        {self.background}
        """