import os
from pathlib import Path
from unstructured.partition.pdf import partition_pdf

# Input and output folders
input_folder = "/content/data"  # Change this to your PDF folder path
output_folder = "/content/extracted_folder"    # Change this to your output folder path

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Get all PDF files
pdf_files = list(Path(input_folder).glob("*.pdf"))
print(f"Found {len(pdf_files)} PDF files")

# Process each PDF
for pdf_path in pdf_files:
    try:
        print(f"Processing: {pdf_path.name}")
        
        # Extract elements from PDF using unstructured
        elements = partition_pdf(
            filename=str(pdf_path),
            strategy="auto",  # Options: "auto", "fast", "hi_res", "ocr_only"
            extract_images_in_pdf=False,
            infer_table_structure=False,
        )
        
        # Extract just the text content
        extracted_text = "\n\n".join([str(element) for element in elements])
        
        # Save extracted text to output folder
        output_file = os.path.join(output_folder, f"{pdf_path.stem}_extracted.txt")
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(extracted_text)
            
        print(f"  Saved to: {output_file}")
        print(f"  Extracted {len(elements)} elements")
        
    except Exception as e:
        print(f"  Error processing {pdf_path.name}: {str(e)}")

print("\nExtraction complete!")