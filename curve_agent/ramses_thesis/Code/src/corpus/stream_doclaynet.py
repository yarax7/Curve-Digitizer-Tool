from datasets import load_dataset

def test_dataset_connection():
    print("Connecting to DocLayNet via streaming...")
    # FIX: Added trust_remote_code=True to bypass the Hugging Face security block
    dataset = load_dataset("ds4sd/DocLayNet", split="train", streaming=True, trust_remote_code=True)

    for sample in dataset:
        # Isolate specifically for scientific articles
        if sample["doc_category"] == "scientific_articles":
            doc_name = sample['doc_name']
            print(f"\nSuccess! Found a scientific paper: {doc_name}")
            
            # The ground-truth bounding boxes and labels for evaluation
            categories = sample["objects"]["category"]
            
            # In DocLayNet, category '6' is the ID for Picture/Figure
            print(f"Category IDs found on this page: {categories}")
            print("Note: If '6' is in the list above, this page contains a figure.")
            break 

if __name__ == "__main__":
    test_dataset_connection()