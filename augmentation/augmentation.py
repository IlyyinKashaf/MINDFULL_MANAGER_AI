from llama_index.core import PromptTemplate
from llama_index.core.prompts import PromptType
from typing import List, Dict, Any

# Standard QA template with context
QA_TEMPLATE = PromptTemplate(
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query. If the answer cannot be found in the context, "
    "say 'I cannot find this information in the provided documents.'\n"
    "Query: {query_str}\n"
    "Answer: "
)

# Detailed template with instructions
DETAILED_QA_TEMPLATE = PromptTemplate(
    "You are an expert assistant answering questions based strictly on the provided context.\n\n"
    "CONTEXT:\n"
    "{context_str}\n\n"
    "INSTRUCTIONS:\n"
    "1. Only use information from the context above\n"
    "2. If the context doesn't contain the answer, say: 'I cannot find this information in the provided documents.'\n"
    "3. Cite specific parts of the context when possible\n"
    "4. Be concise but thorough\n"
    "5. Do not make up information\n\n"
    "QUERY: {query_str}\n\n"
    "ANSWER: "
)

# Template with source citations
CITATION_TEMPLATE = PromptTemplate(
    "Answer the query based on the following documents. "
    "For each statement, cite the source document in brackets [1], [2], etc.\n\n"
    "DOCUMENTS:\n"
    "{context_str}\n\n"
    "QUERY: {query_str}\n\n"
    "ANSWER (with citations): "
)

# Multi-turn conversation template
CONVERSATION_TEMPLATE = PromptTemplate(
    "You are a helpful assistant having a conversation. "
    "Use the chat history and context to answer the latest question.\n\n"
    "CHAT HISTORY:\n"
    "{chat_history}\n\n"
    "CONTEXT:\n"
    "{context_str}\n\n"
    "CURRENT QUESTION: {query_str}\n\n"
    "ANSWER: "
)

# Template with grounding check
GROUNDED_TEMPLATE = PromptTemplate(
    "CONTEXT:\n"
    "{context_str}\n\n"
    "QUERY: {query_str}\n\n"
    "First, determine if the query can be answered from the context.\n"
    "If YES, provide the answer based ONLY on the context.\n"
    "If NO, respond: 'I cannot answer this question based on the provided documents.'\n\n"
    "Can answer from context? (YES/NO): "
    "Answer: "
)

# Summary template
SUMMARY_TEMPLATE = PromptTemplate(
    "Summarize the following document in 3-5 sentences:\n\n"
    "{text}\n\n"
    "SUMMARY: "
)

# Query rewriting template
QUERY_REWRITE_TEMPLATE = PromptTemplate(
    "Rewrite the following query to be more specific and searchable:\n\n"
    "Original: {query}\n"
    "Rewritten: "
)

class PromptManager:
    """Manage prompt templates"""

    def __init__(self):
        self.templates = {
            "qa": QA_TEMPLATE,
            "detailed": DETAILED_QA_TEMPLATE,
            "citation": CITATION_TEMPLATE,
            "conversation": CONVERSATION_TEMPLATE,
            "grounded": GROUNDED_TEMPLATE,
            "summary": SUMMARY_TEMPLATE,
            "query_rewrite": QUERY_REWRITE_TEMPLATE
        }

        self.current_template = "qa"

    def get_template(self, name: str = None) -> PromptTemplate:
        """Get template by name"""
        if name is None:
            name = self.current_template
        return self.templates.get(name, QA_TEMPLATE)

    def set_template(self, name: str):
        """Set current template"""
        if name in self.templates:
            self.current_template = name
            return True
        return False

    def format_prompt(self,
                     template_name: str,
                     **kwargs) -> str:
        """Format prompt with variables"""
        template = self.get_template(template_name)
        return template.format(**kwargs)

    def create_custom_template(self,
                              template_str: str,
                              name: str) -> PromptTemplate:
        """Create and add custom template"""
        template = PromptTemplate(template_str)
        self.templates[name] = template
        return template

def main():
    """Test prompt templates"""

    manager = PromptManager()

    # Example context and query
    context = "Document 1: Workplace culture includes values and behaviors. Document 2: Employee health impacts productivity."
    query = "How does workplace culture affect employee health?"

    # Test different templates
    for template_name in ["qa", "detailed", "citation", "grounded"]:
        print(f"\n📝 Template: {template_name.upper()}")
        print("="*50)

        prompt = manager.format_prompt(
            template_name,
            context_str=context,
            query_str=query,
            chat_history="User: What is workplace culture?\nAssistant: Workplace culture refers to..."
        )

        print(prompt[:300] + "...")

if __name__ == "__main__":
    main()