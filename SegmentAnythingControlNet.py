import torch
import cv2
import numpy as np
from PIL import Image
from segment_anything import sam_model_registry, SamPredictor
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

# ---------------- Configuration ----------------
IMAGE_PATH = "image1 - initial.jpg"         # Input image
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"  # Path to SAM model
OUTPUT_MASK = "idol_mask.png"
OUTPUT_EDGES = "idol_edges.png"
OUTPUT_RESTORED = "restored_idol.png"

# Prompt for restoration
PROMPT = "Restore the damaged Sursundari idol with realistic texture, preserving artistic style"
NEGATIVE_PROMPT = "low quality, blurry, deformed"
GUIDANCE_SCALE = 7.5
NUM_STEPS = 30

# ---------------- Step 1: Load SAM ---------------- 
print("Loading SAM model...")
model_type = "vit_h"
sam = sam_model_registry[model_type](checkpoint=SAM_CHECKPOINT)
sam.eval()
predictor = SamPredictor(sam)

# Load input image
image = cv2.imread(IMAGE_PATH)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
predictor.set_image(image_rgb)

# Generate mask automatically
print("Generating mask with SAM...")
masks, scores, logits = predictor.predict()  # Modify if you want manual points
combined_mask = np.any(masks, axis=0).astype(np.uint8) * 255
cv2.imwrite(OUTPUT_MASK, combined_mask)
print(f"Mask saved as {OUTPUT_MASK}")

# ---------------- Step 2: Extract Canny edges ----------------
print("Extracting Canny edges...")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, threshold1=100, threshold2=200)
cv2.imwrite(OUTPUT_EDGES, edges)
print(f"Edges saved as {OUTPUT_EDGES}")

# ---------------- Step 3: Load ControlNet + Stable Diffusion ----------------
print("Loading ControlNet and Stable Diffusion pipeline...")
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16
)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16
)
pipe.to("cuda")
pipe.enable_xformers_memory_efficient_attention()

# Load images
control_image = Image.open(OUTPUT_EDGES).convert("RGB")
mask_image = Image.open(OUTPUT_MASK).convert("L")
input_image = Image.fromarray(image_rgb)

# ---------------- Step 4: Run Restoration ----------------
print("Running restoration with ControlNet + Stable Diffusion...")
restored = pipe(
    prompt=PROMPT,
    negative_prompt=NEGATIVE_PROMPT,
    image=input_image,
    control_image=control_image,
    mask_image=mask_image,
    guidance_scale=GUIDANCE_SCALE,
    num_inference_steps=NUM_STEPS
).images[0]

# Save restored image
restored.save(OUTPUT_RESTORED)
print(f"Restored image saved as {OUTPUT_RESTORED}")
print("Restoration complete!")
