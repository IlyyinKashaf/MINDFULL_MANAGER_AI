import os
from pathlib import Path
from llama_index.core import Document
import json

# Configuration
input_folder = "/content/cleaned_data"  # Folder with extracted .txt files
output_folder = "/content/categorized"   # Folder for processed documents

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Define thematic categories and their keywords
THEME_KEYWORDS = {
    "Impact on Health": ["impact", "result", "risk", "burnout", "depression", "anxiety", "stress", "health", "wellbeing", "mental"],
    "Toxic Behaviors to Watch For": ["behavior", "phrase", "stay strong", "everything will be fine", "toxic", "gaslighting", "bullying", "harassment", "microaggression"],
    "Workplace Culture Reasons": ["culture", "communication", "trust", "unprofessional", "values", "ethics", "environment", "collaboration", "teamwork"],
    "Leadership & Management": ["leader", "manager", "supervisor", "direct report", "team lead", "management", "oversight"],
    "Performance & Productivity": ["performance", "productivity", "efficiency", "output", "deadline", "goal", "target", "kpi"],
    "Career Development": ["career", "growth", "promotion", "development", "skill", "training", "learning", "advancement"],
    "Conflict & Resolution": ["conflict", "disagreement", "dispute", "resolution", "mediation", "negotiation", "problem"],
}

def categorize_text(text):
    """Categorize text based on keywords"""
    text_lower = text.lower()

    for category, keywords in THEME_KEYWORDS.items():
        if any(keyword in text_lower for keyword in keywords):
            return category

    return "General"

# Process all text files
all_docs = []
file_count = 0

print("Starting thematic extraction with LlamaIndex...")

# Read each extracted text file
for txt_file in Path(input_folder).glob("*.txt"):
    try:
        print(f"\nProcessing: {txt_file.name}")

        with open(txt_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Split content into paragraphs/sections for better granularity
        paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]

        # Create LlamaIndex documents with thematic metadata
        for para in paragraphs:
            # Determine theme category
            category = categorize_text(para)

            # Create document with metadata
            doc = Document(
                text=para,
                metadata={
                    "topic": category,
                    "source_file": txt_file.name,
                    "theme_category": category,
                }
            )

            all_docs.append(doc)

        file_count += 1
        print(f"  Created {len(paragraphs)} documents from {txt_file.name}")

    except Exception as e:
        print(f"  Error processing {txt_file.name}: {str(e)}")

print(f"\nCreated {len(all_docs)} total documents from {file_count} files")

# Group documents by theme for analysis
theme_groups = {}
for doc in all_docs:
    theme = doc.metadata["theme_category"]
    if theme not in theme_groups:
        theme_groups[theme] = []
    theme_groups[theme].append(doc)

# Print summary by theme
print("\n=== THEMATIC EXTRACTION SUMMARY ===")
for theme, docs in theme_groups.items():
    print(f"\n{theme}: {len(docs)} documents")
    # Show a sample from each theme
    if docs:
        sample = docs[0].text[:150] + "..." if len(docs[0].text) > 150 else docs[0].text
        print(f"  Sample: {sample}")

# Save processed documents for later use
output_file = os.path.join(output_folder, "thematic_documents.json")
documents_data = [
    {
        "text": doc.text,
        "metadata": doc.metadata,
        "doc_id": doc.doc_id,
    }
    for doc in all_docs
]

with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(documents_data, f, indent=2, ensure_ascii=False)

print(f"\n✅ Saved {len(documents_data)} thematic documents to: {output_file}")

# Example: How to query specific themes later
print("\n=== QUERY EXAMPLES ===")
manager_health_docs = [doc for doc in all_docs if doc.metadata["theme_category"] == "Impact on Health"]
print(f"Found {len(manager_health_docs)} documents about Impact on Health")

toxic_behavior_docs = [doc for doc in all_docs if doc.metadata["theme_category"] == "Toxic Behaviors to Watch For"]
print(f"Found {len(toxic_behavior_docs)} documents about Toxic Behaviors")

workplace_culture_docs = [doc for doc in all_docs if doc.metadata["theme_category"] == "Workplace Culture Reasons"]
print(f"Found {len(workplace_culture_docs)} documents about Workplace Culture")

print("\n✅ Thematic extraction complete!")