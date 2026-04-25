from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
)

# Load model and processor
model_path = "nvidia/NVIDIA-Nemotron-Parse-v1.2"  # Or use a local path
device = "cuda:0"

model = (
    AutoModel.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
    )
    .to(device)
    .eval()
)
tokenizer = AutoTokenizer.from_pretrained(model_path)
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

# Define the directory
input_dir = Path("./inputs")

# List all files with specific image extensions
image_filenames = [f for f in input_dir.iterdir() if f.suffix.lower() in {".png"}]
image_filenames.sort()
for filename in image_filenames:
    image = Image.open(filename)

    # predict_no_text_in_pic = skip text extraction from pictures, reducing generation time by avoiding unnecessary tokens.
    task_prompt = "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"

    # Process image
    inputs = processor(
        images=[image], text=task_prompt, return_tensors="pt", add_special_tokens=False
    ).to(device)

    generation_config = GenerationConfig.from_pretrained(
        model_path, trust_remote_code=True
    )
    # Generate text
    outputs = model.generate(**inputs, generation_config=generation_config)

    # Decode the generated text
    generated_text = processor.batch_decode(outputs, skip_special_tokens=True)[0]

    stripped_filename = Path(filename).stem
    output_path = f"./outputs/{stripped_filename}.md"
    f = open(output_path, "w")
    print(generated_text, file=f)
    f.close()

    print(f"{stripped_filename} output saved.")
