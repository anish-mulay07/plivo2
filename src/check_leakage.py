import json

def load_texts(filepath):
    texts = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line)
            texts.add(obj['text'])
    return texts

def check_leakage():
    train_texts = load_texts('data/train.jsonl')
    dev_texts = load_texts('data/dev.jsonl')
    
    common = train_texts.intersection(dev_texts)
    
    print(f"Train size (unique texts): {len(train_texts)}")
    print(f"Dev size (unique texts): {len(dev_texts)}")
    print(f"Number of common texts: {len(common)}")
    
    if len(common) > 0:
        print("\nSample common texts:")
        for t in list(common)[:5]:
            print(f"- {t}")

if __name__ == "__main__":
    check_leakage()
