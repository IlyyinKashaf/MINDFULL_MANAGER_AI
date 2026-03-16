# check_collection_info.py
import json
from pathlib import Path

# Read collection_info.json
info_path = Path(__file__).parent / "vector_db" / "vector_database" / "collection_info.json"

if info_path.exists():
    with open(info_path, 'r') as f:
        data = json.load(f)
        print("📄 collection_info.json contents:")
        print(json.dumps(data, indent=2))
else:
    print("❌ collection_info.json not found")