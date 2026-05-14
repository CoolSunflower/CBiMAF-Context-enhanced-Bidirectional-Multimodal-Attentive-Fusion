import os
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch

from transformers import AutoProcessor, AutoModelForCausalLM

# =========================================================
# CONFIG
# =========================================================

DATASET_DIR = "../Dataset"
IMG_DIR = os.path.join(DATASET_DIR, "Img")

CSV_FILES = [
    "training_set.csv",
    "validation_set.csv",
    "testing_set.csv"
]

MODEL_ID = "microsoft/Florence-2-large"

BATCH_SIZE = 64          # A100 can easily handle this
MAX_NEW_TOKENS = 256

PROMPT = "<MORE_DETAILED_CAPTION>"

device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# LOAD MODEL
# =========================================================

print("Loading Florence-2 model...")

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    trust_remote_code=True
).to(device)

model.eval()

print("Model loaded successfully!")

# =========================================================
# BATCH CAPTION FUNCTION
# =========================================================

@torch.no_grad()
def generate_captions_batch(image_paths):

    images = []

    for path in image_paths:
        try:
            image = Image.open(path).convert("RGB")
            images.append(image)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            images.append(Image.new("RGB", (224, 224), color="white"))

    prompts = [PROMPT] * len(images)

    inputs = processor(
        text=prompts,
        images=images,
        return_tensors="pt",
        padding=True
    ).to(device)

    inputs = {
        k: (v.to(device, dtype=torch.float16) if v.dtype == torch.float32 else v.to(device))
        for k, v in inputs.items()
    }

    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=MAX_NEW_TOKENS,
        num_beams=4,
        do_sample=False
    )

    generated_texts = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False
    )

    captions = []

    for text, image in zip(generated_texts, images):
        try:
            parsed = processor.post_process_generation(
                text,
                task=PROMPT,
                image_size=image.size
            )

            caption = parsed[PROMPT]

            if isinstance(caption, list):
                caption = " ".join(map(str, caption))

            captions.append(str(caption))

        except Exception as e:
            print(f"Parsing error: {e}")
            captions.append("")

    return captions

# =========================================================
# PROCESS CSV FILES
# =========================================================

for csv_name in CSV_FILES:

    csv_path = os.path.join(DATASET_DIR, csv_name)

    if not os.path.exists(csv_path):
        print(f"Skipping missing file: {csv_name}")
        continue

    print(f"\nProcessing {csv_name}")

    df = pd.read_csv(csv_path)

    image_paths = [
        os.path.join(IMG_DIR, img_name)
        for img_name in df["image_name"]
    ]

    all_captions = []

    for i in tqdm(range(0, len(image_paths), BATCH_SIZE)):

        batch_paths = image_paths[i:i + BATCH_SIZE]

        batch_captions = generate_captions_batch(batch_paths)

        all_captions.extend(batch_captions)

    df["Context_Caption"] = all_captions

    save_path = csv_path.replace(".csv", "_context.csv")

    df.to_csv(save_path, index=False)

    print(f"Saved: {save_path}")

print("\nDONE")