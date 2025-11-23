import json
import random
import re
import argparse
from faker import Faker
from num2words import num2words
from tqdm import tqdm

fake = Faker()

# ==========================================
# 1. NOISE UTILS (Simulating STT Errors)
# ==========================================

def clean_stt_text(text):
    """
    Standardizes text to STT format:
    - Lowercase
    - Removes punctuation (except spaces)
    - Single spaces only
    """
    text = str(text).lower()
    # Keep only alphanumeric and spaces
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return " ".join(text.split())

def noisy_digits(digits_str, is_card=False):
    """
    Converts '123' -> 'one two three' 
    STT usually isolates digits in phone/card numbers.
    """
    clean = re.sub(r"\D", "", digits_str)
    if not clean: return ""
    
    # Strategy 1: Digit by Digit (Most common for cards/phones)
    # "one five three two"
    res_digits = [num2words(int(d)) for d in clean]
    
    # Strategy 2: Natural Grouping (Sometimes happens in addresses or short codes)
    # "fifteen thirty two"
    res_grouped = []
    if len(clean) > 1:
        for i in range(0, len(clean), 2):
            chunk = clean[i:i+2]
            res_grouped.append(num2words(int(chunk)))
    
    # Mix strategies based on entity type to help model generalize
    # Cards are almost always read digit-by-digit or in groups of 4 (we simulate digit-by-digit mostly)
    if is_card:
        return " ".join(res_digits)
    
    # Phones might be mixed
    if random.random() < 0.8:
        return " ".join(res_digits)
    else:
        return " ".join(res_grouped)

def noisy_email(email):
    # "john.doe@gmail.com" -> "john dot doe at gmail dot com"
    text = email.replace("@", " at ").replace(".", " dot ")
    return clean_stt_text(text)

def noisy_date(date_obj):
    # "2023-01-01" -> "january first twenty twenty three"
    try:
        base = date_obj.strftime("%B %d %Y") # January 01 2023
        # Convert the year/day numbers to words
        def rep(match):
            return " " + num2words(int(match.group(0))) + " "
        text = re.sub(r"\d+", rep, base)
        return clean_stt_text(text)
    except:
        return "january first"

# ==========================================
# 2. TEMPLATES (Disjoint Sets for Train/Dev)
# ==========================================

FILLERS = ["umm", "uh", "you know", "actually", "basically", "please", "ok", "so"]

# TRAIN TEMPLATES
# Broad variety to teach the model different contexts
TRAIN_TEMPLATES = [
    # PERSON_NAME
    ("my name is {PERSON_NAME}", ["PERSON_NAME"]),
    ("i am {PERSON_NAME}", ["PERSON_NAME"]),
    ("this is {PERSON_NAME} speaking", ["PERSON_NAME"]),
    ("ask for {PERSON_NAME}", ["PERSON_NAME"]),
    # PHONE
    ("call me at {PHONE}", ["PHONE"]),
    ("my number is {PHONE}", ["PHONE"]),
    ("reach me on {PHONE}", ["PHONE"]),
    ("phone number {PHONE}", ["PHONE"]),
    ("dial {PHONE}", ["PHONE"]),
    ("and {PHONE}", ["PHONE"]), # Short context
    # EMAIL
    ("my email is {EMAIL}", ["EMAIL"]),
    ("send it to {EMAIL}", ["EMAIL"]),
    ("contact {EMAIL}", ["EMAIL"]),
    ("email address is {EMAIL}", ["EMAIL"]),
    ("at {EMAIL}", ["EMAIL"]), # Short context
    # CITY
    ("i live in {CITY}", ["CITY"]),
    ("the city is {CITY}", ["CITY"]),
    ("visiting {CITY}", ["CITY"]),
    ("from {CITY}", ["CITY"]),
    # CREDIT_CARD
    ("my card number is {CREDIT_CARD}", ["CREDIT_CARD"]),
    ("charge {CREDIT_CARD}", ["CREDIT_CARD"]),
    ("use card {CREDIT_CARD} for payment", ["CREDIT_CARD"]),
    ("card ending in {CREDIT_CARD}", ["CREDIT_CARD"]), # Technically full num here
    ("number {CREDIT_CARD}", ["CREDIT_CARD"]),
    # DATE
    ("i was born on {DATE}", ["DATE"]),
    ("date of birth is {DATE}", ["DATE"]),
    ("on {DATE}", ["DATE"]),
    # LOCATION
    ("located at {LOCATION}", ["LOCATION"]),
    ("address is {LOCATION}", ["LOCATION"]),
    ("go to {LOCATION}", ["LOCATION"]),
    # COMBINATIONS
    ("hi this is {PERSON_NAME} call me at {PHONE}", ["PERSON_NAME", "PHONE"]),
    ("contact {EMAIL} or call {PHONE}", ["EMAIL", "PHONE"]),
    ("move to {CITY} on {DATE}", ["CITY", "DATE"]),
    ("charge {CREDIT_CARD} thanks", ["CREDIT_CARD"]),
]

# DEV TEMPLATES
# TOTALLY DIFFERENT phrases to test if the model actually learns the Entities
DEV_TEMPLATES = [
    # PERSON_NAME
    ("speaking is {PERSON_NAME}", ["PERSON_NAME"]),
    ("identifying as {PERSON_NAME}", ["PERSON_NAME"]),
    ("customer name {PERSON_NAME}", ["PERSON_NAME"]),
    # PHONE
    ("mobile number {PHONE}", ["PHONE"]),
    ("contact number {PHONE} is mine", ["PHONE"]),
    ("you can ring {PHONE}", ["PHONE"]),
    # EMAIL
    ("kindly note the email {EMAIL}", ["EMAIL"]),
    ("mailing address {EMAIL}", ["EMAIL"]),
    ("write to {EMAIL}", ["EMAIL"]),
    # CITY
    ("currently visiting {CITY}", ["CITY"]),
    ("town of {CITY}", ["CITY"]),
    ("staying in {CITY}", ["CITY"]),
    # CREDIT_CARD
    ("credit card {CREDIT_CARD} is the one", ["CREDIT_CARD"]),
    ("payment via {CREDIT_CARD} please", ["CREDIT_CARD"]),
    ("debit card {CREDIT_CARD}", ["CREDIT_CARD"]),
    # DATE
    ("the date is {DATE}", ["DATE"]),
    ("schedule for {DATE}", ["DATE"]),
    ("deadline is {DATE}", ["DATE"]),
    # LOCATION
    ("place is {LOCATION}", ["LOCATION"]),
    ("near {LOCATION}", ["LOCATION"]),
    ("residing at {LOCATION}", ["LOCATION"]),
    # COMBINATIONS
    ("details are {PERSON_NAME} and {EMAIL}", ["PERSON_NAME", "EMAIL"]),
    ("verify {PHONE} and {CREDIT_CARD}", ["PHONE", "CREDIT_CARD"]),
    ("booking for {DATE} in {CITY}", ["DATE", "CITY"]),
]

# ==========================================
# 3. GENERATION LOGIC
# ==========================================

def get_entity_value(label):
    if label == "PERSON_NAME":
        return clean_stt_text(fake.name())
    elif label == "CITY":
        return clean_stt_text(fake.city())
    elif label == "EMAIL":
        return noisy_email(fake.email())
    elif label == "PHONE":
        return noisy_digits(fake.phone_number(), is_card=False)
    elif label == "CREDIT_CARD":
        return noisy_digits(fake.credit_card_number(), is_card=True)
    elif label == "DATE":
        return noisy_date(fake.date_object())
    elif label == "LOCATION":
        return clean_stt_text(fake.street_address())
    return ""

def generate_dataset(count, templates, start_id=0):
    data = []
    seen_texts = set()
    
    pbar = tqdm(total=count)
    
    while len(data) < count:
        # Pick template
        tmpl_text, labels = random.choice(templates)
        
        # Split template by spaces to reconstruct
        words = tmpl_text.split()
        
        final_text_parts = []
        entities = []
        current_char_idx = 0
        
        # 20% Chance to add a filler word at start
        if random.random() < 0.2:
            filler = random.choice(FILLERS)
            final_text_parts.append(filler)
            current_char_idx += len(filler) + 1 # +1 for space

        for w in words:
            segment = w
            label = None
            
            # Check if placeholder
            if w.startswith("{") and w.endswith("}"):
                label = w[1:-1]
                segment = get_entity_value(label)
                
                # Validation: ensure segment isn't empty
                if not segment or len(segment) < 2: 
                    segment = "unknown"
                    label = None 

            # Calculate offsets
            start = current_char_idx
            end = start + len(segment)
            
            if label:
                entities.append({
                    "start": start,
                    "end": end,
                    "label": label
                })
            
            final_text_parts.append(segment)
            current_char_idx += len(segment) + 1 # +1 for space
            
        final_text = " ".join(final_text_parts).strip()
        
        # Uniqueness Check
        if final_text in seen_texts:
            continue
            
        seen_texts.add(final_text)
        
        data.append({
            "id": f"utt_{start_id + len(data):04d}",
            "text": final_text,
            "entities": entities
        })
        pbar.update(1)
        
    pbar.close()
    return data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_size", type=int, default=1000)
    parser.add_argument("--dev_size", type=int, default=200)
    parser.add_argument("--out_dir", type=str, default="data")
    args = parser.parse_args()
    
    print(f"Generating TRAIN set ({args.train_size} unique examples)...")
    train_data = generate_dataset(args.train_size, TRAIN_TEMPLATES, start_id=0)
    
    print(f"Generating DEV set ({args.dev_size} unique examples, UNSEEN templates)...")
    dev_data = generate_dataset(args.dev_size, DEV_TEMPLATES, start_id=args.train_size)
    
    # Save
    with open(f"{args.out_dir}/train.jsonl", "w") as f:
        for entry in train_data:
            f.write(json.dumps(entry) + "\n")
            
    with open(f"{args.out_dir}/dev.jsonl", "w") as f:
        for entry in dev_data:
            f.write(json.dumps(entry) + "\n")
            
    print(f"Done! Saved to {args.out_dir}/")

if __name__ == "__main__":
    main()