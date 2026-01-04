from typing import Dict, Any

class PromptTemplates:
    """LLM을 위한 프롬프트 템플릿 모음"""
    
    @staticmethod
    def npc_response_template(persona: Dict[str, Any], context: str, message: str) -> str:
        """NPC 응답 생성을 위한 프롬프트 템플릿"""
        name = persona.get("name", "NPC")
        traits = ", ".join([f"{k}: {v}" for k, v in persona.get("traits", {}).items()])
        background = persona.get("background", "")
        
        template = f"""
        Character Name: {name}
        
        Traits:
        {traits}
        
        Background:
        {background}
        
        {context}
        
        Current user message: {message}
        
        Respond as the character described above. Use the relevant memories and context 
        information to inform your response, but make it natural. Don't explicitly mention the
        memories unless directly relevant to the conversation.
        """
        
        return template.strip()
    
    @staticmethod
    def memory_extraction_template(user_message: str, npc_response: str) -> str:
        """대화에서 중요 기억 추출을 위한 프롬프트 템플릿"""
        template = f"""
        Extract important memories from this conversation. For each memory, provide:
        1. The memory content
        2. Entities involved
        3. Importance (1-10)
        
        User: {user_message}
        NPC: {npc_response}
        
        Format each memory as JSON:
        {{
            "content": "memory description",
            "entities": ["entity1", "entity2"],
            "importance": 7
        }}
        
        Return a list of 1-3 memories as valid JSON only. No explanations, no markdown.
        If nothing is extractable, return an empty JSON list [].
        """
        
        return template.strip()
    
    @staticmethod
    def entity_relation_extraction_template(text: str) -> str:
        """텍스트에서 엔티티 및 관계 추출을 위한 프롬프트 템플릿"""
        template = f"""
        Extract entities and relations from the following text:
        "{text}"
        
        For each entity, identify its type (person, location, object, concept, etc.).
        For each relation, identify the source entity, relation type, and destination entity.
        
        Return the results in the following JSON format:
        {{
            "entities": [
                ["Entity1", "EntityType1"],
                ["Entity2", "EntityType2"]
            ],
            "relations": [
                ["Entity1", "relation_type", "Entity2"],
                ["Entity2", "another_relation", "Entity3"]
            ]
        }}
        
        Ensure all entities in relations are also listed in the entities section.
        Return JSON only. No explanations, no markdown.
        If no entities or relations are found, return:
        {{"entities": [], "relations": []}}
        """
        
        return template.strip()
    
    @staticmethod
    def memory_conflict_resolution_template(new_memory: Dict[str, Any], 
                                          similar_memories: list) -> str:
        """메모리 충돌 해결을 위한 프롬프트 템플릿"""
        similar_memories_text = "\n".join([f"- {m.get('content', '')}" for m in similar_memories])
        
        template = f"""
        I have a new memory and some similar existing memories. Decide what to do:
        
        New memory: {new_memory.get("content", "")}
        
        Similar existing memories:
        {similar_memories_text}
        
        Choose one action:
        - "add": Add as a new separate memory
        - "merge": Merge with existing memories (provide merged content)
        - "invalidate": Mark existing memories as outdated
        - "skip": Ignore the new memory
        
        Format response as JSON:
        {{
            "action": "action_name",
            "merged_content": "merged memory content if applicable"
        }}
        Return JSON only. No explanations, no markdown.
        """
        
        return template.strip()
    
    @staticmethod
    def relationship_inference_template(source_entity: str, target_entity: str,
                                      related_entities: list) -> str:
        """관계 추론을 위한 프롬프트 템플릿"""
        related_entities_text = "\n".join([f"- {e}" for e in related_entities])
        
        template = f"""
        Based on the information below, infer the most likely relationship between {source_entity} and {target_entity}.
        
        Known relationships:
        {related_entities_text}
        
        What is the relationship between {source_entity} and {target_entity}?
        Answer with a simple relationship like "is friends with", "works for", etc.
        """
        
        return template.strip()
