import os
import re
import json
from pathlib import Path
from llama_index.core import Document
import nltk
from nltk.tokenize import sent_tokenize

# Download NLTK data if needed
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Configuration
input_folder = "/content/extracted data "  # Folder with extracted .txt files
output_folder = "/content/cleaned_data"    # Folder for cleaned documents

# Create output folder
os.makedirs(output_folder, exist_ok=True)

class TextCleaner:
    """Clean extracted text by removing metadata and unwanted elements"""

    def __init__(self):
        # Common patterns to remove
        self.patterns = {
            # Page numbers
            'page_numbers': [
                r'\n\s*Page \d+\s*\n',
                r'\n\s*p\.?\s*\d+\s*\n',
                r'\n\s*\d+\s*\n\s*$',
                r'^\s*\d+\s*\n',
                r'\[\d+\]',  # [1], [2], etc.
            ],

            # Headers and footers
            'headers_footers': [
                r'\n.*?Confidential.*?\n',
                r'\n.*?Draft.*?\n',
                r'\n.*?Copyright.*?\n',
                r'\n.*?All rights reserved.*?\n',
                r'\n.*?^\s*[A-Z][A-Z\s]+[A-Z]\s*\n',  # ALL CAPS lines
            ],

            # References and citations
            'references': [
                r'References?\s*\n.*?(?=\n\n|\Z)',
                r'Bibliography\s*\n.*?(?=\n\n|\Z)',
                r'Works Cited\s*\n.*?(?=\n\n|\Z)',
                r'\[\d+\]\s+.*?(?=\n|$)',  # [1] Author, Year
                r'\([A-Za-z]+,?\s+\d{4}\)',  # (Author, 2020)
                r'[A-Za-z]+\s+et\s+al\.\s*\(\d{4}\)',  # Author et al. (2020)
            ],

            # Author information
            'author_info': [
                r'\n\s*By:\s*.*?\n',
                r'\n\s*Author:\s*.*?\n',
                r'\n\s*Submitted by:\s*.*?\n',
                r'\n\s*Prepared by:\s*.*?\n',
            ],

            # Table of contents
            'toc': [
                r'Table of Contents\s*\n.*?(?=\n\n|\Z)',
                r'Contents\s*\n.*?(?=\n\n|\Z)',
                r'\.{2,}\s*\d+\s*\n',  # ...... 10
            ],

            # URLs and emails
            'contact_info': [
                r'https?://\S+',
                r'www\.\S+',
                r'[\w\.-]+@[\w\.-]+\.\w+',
                r'Phone:\s*[\d\s\-\(\)]+',
                r'Fax:\s*[\d\s\-\(\)]+',
            ],

            # Dates
            'dates': [
                r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',  # MM/DD/YYYY
                r'\b\d{4}-\d{2}-\d{2}\b',  # YYYY-MM-DD
                r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
            ],

            # Legal disclaimers
            'disclaimers': [
                r'Disclaimer:.*?(?=\n\n|\Z)',
                r'Confidentiality Notice:.*?(?=\n\n|\Z)',
                r'This message contains confidential information.*?(?=\n\n|\Z)',
            ]
        }

        # Compile regex patterns
        self.compiled_patterns = {}
        for category, pattern_list in self.patterns.items():
            self.compiled_patterns[category] = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in pattern_list]

    def is_metadata_line(self, line):
        """Check if a line is likely metadata"""
        line = line.strip()

        # Too short
        if len(line) < 10:
            return True

        # Mostly numbers
        if sum(c.isdigit() for c in line) / len(line) > 0.3:
            return True

        # Just a date
        date_patterns = [
            r'^\d{1,2}/\d{1,2}/\d{2,4}$',
            r'^\d{4}-\d{2}-\d{2}$',
            r'^[A-Z][a-z]+ \d{1,2},? \d{4}$',
        ]
        if any(re.match(p, line) for p in date_patterns):
            return True

        # Just a page number
        if re.match(r'^p\.?\s*\d+$', line, re.IGNORECASE):
            return True

        # Just a number
        if re.match(r'^\d+$', line):
            return True

        return False

    def clean_text(self, text):
        """Main cleaning function"""
        original_length = len(text)

        # Remove patterns
        for category, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                text = pattern.sub(' ', text)

        # Split into lines for line-by-line cleaning
        lines = text.split('\n')
        cleaned_lines = []

        for line in lines:
            # Skip empty lines after stripping
            if not line.strip():
                continue

            # Skip metadata lines
            if self.is_metadata_line(line):
                continue

            # Clean extra whitespace
            line = re.sub(r'\s+', ' ', line).strip()

            if line:  # Keep if not empty
                cleaned_lines.append(line)

        # Rejoin with proper spacing
        cleaned_text = '\n'.join(cleaned_lines)

        # Remove repeated empty lines
        cleaned_text = re.sub(r'\n\s*\n', '\n\n', cleaned_text)

        print(f"  Removed {original_length - len(cleaned_text)} characters")

        return cleaned_text

    def extract_metadata_from_text(self, text):
        """Extract metadata that might be useful to keep separately"""
        metadata = {}

        # Try to find title (first few lines)
        lines = text.split('\n')
        for line in lines[:5]:
            line = line.strip()
            if line and len(line) > 20 and line.isupper():
                metadata['possible_title'] = line
                break

        # Try to find author
        author_match = re.search(r'(?:Author|By):\s*(.*?)(?:\n|$)', text, re.IGNORECASE)
        if author_match:
            metadata['author'] = author_match.group(1).strip()

        # Try to find date
        date_match = re.search(r'(?:Date|Published):\s*(.*?)(?:\n|$)', text, re.IGNORECASE)
        if date_match:
            metadata['date'] = date_match.group(1).strip()

        return metadata

# Initialize cleaner
cleaner = TextCleaner()

# Process all text files
all_cleaned_docs = []
file_count = 0

print("Starting text cleaning process...")

for txt_file in Path(input_folder).glob("*.txt"):
    try:
        print(f"\nProcessing: {txt_file.name}")

        with open(txt_file, 'r', encoding='utf-8') as f:
            original_text = f.read()

        # Clean the text
        cleaned_text = cleaner.clean_text(original_text)

        # Extract metadata that might be useful
        extracted_metadata = cleaner.extract_metadata_from_text(original_text)

        # Create document with metadata
        doc = Document(
            text=cleaned_text,
            metadata={
                "source_file": txt_file.name,
                "original_length": len(original_text),
                "cleaned_length": len(cleaned_text),
                "reduction_percent": round((1 - len(cleaned_text)/len(original_text)) * 100, 2),
                **extracted_metadata
            }
        )

        all_cleaned_docs.append(doc)

        # Save cleaned text separately
        cleaned_file = os.path.join(output_folder, f"{txt_file.stem}_cleaned.txt")
        with open(cleaned_file, 'w', encoding='utf-8') as f:
            f.write(cleaned_text)

        print(f"  Original size: {len(original_text)} chars")
        print(f"  Cleaned size: {len(cleaned_text)} chars")
        print(f"  Reduction: {doc.metadata['reduction_percent']}%")
        print(f"  Saved to: {cleaned_file}")

        file_count += 1

    except Exception as e:
        print(f"  Error processing {txt_file.name}: {str(e)}")

# Save all cleaned documents as JSON
output_json = os.path.join(output_folder, "cleaned_documents.json")
documents_data = [
    {
        "text": doc.text,
        "metadata": doc.metadata,
        "doc_id": doc.doc_id,
    }
    for doc in all_cleaned_docs
]

with open(output_json, 'w', encoding='utf-8') as f:
    json.dump(documents_data, f, indent=2, ensure_ascii=False)

print(f"\n✅ Saved {len(documents_data)} cleaned documents to: {output_json}")

# Print summary statistics
print("\n=== CLEANING SUMMARY ===")
total_original = sum(doc.metadata['original_length'] for doc in all_cleaned_docs)
total_cleaned = sum(doc.metadata['cleaned_length'] for doc in all_cleaned_docs)
avg_reduction = sum(doc.metadata['reduction_percent'] for doc in all_cleaned_docs) / len(all_cleaned_docs) if all_cleaned_docs else 0

print(f"Files processed: {file_count}")
print(f"Total original characters: {total_original:,}")
print(f"Total cleaned characters: {total_cleaned:,}")
print(f"Average reduction: {avg_reduction:.2f}%")

# Show sample of before and after
if all_cleaned_docs:
    print("\n=== SAMPLE CLEANING ===")
    sample_doc = all_cleaned_docs[0]
    print(f"\nFile: {sample_doc.metadata['source_file']}")

    # Get original text for this file
    original_file = os.path.join(input_folder, sample_doc.metadata['source_file'])
    with open(original_file, 'r', encoding='utf-8') as f:
        original_sample = f.read()[:500] + "..." if len(f.read()) > 500 else f.read()

    print("\nORIGINAL (first 500 chars):")
    print("-" * 50)
    print(original_sample)

    print("\nCLEANED (first 500 chars):")
    print("-" * 50)
    print(sample_doc.text[:500] + "..." if len(sample_doc.text) > 500 else sample_doc.text)

print("\n✅ Text cleaning complete!")