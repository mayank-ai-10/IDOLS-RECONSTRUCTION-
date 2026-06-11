import subprocess
import os
import shutil

# --- Configuration ---
# 1. Your original idol image file name
IMAGE_FILE = 'image4 - initial.jpg'  # Replace with the name of your idol image if different

# 2. The corrected black-and-white mask file name
MASK_FILE = 'image4 - mask.jpg'  # This is the mask you confirmed as correct

# 3. Directories for input and output (IOPaint uses directories for batch processing)
INPUT_DIR = 'input_for_lama'
OUTPUT_DIR = 'image2 - generated'

# 4. Processing Device (Choose based on your hardware)
#    - 'cuda' for NVIDIA GPU (Fastest)
#    - 'cpu' for CPU (Slower, but works everywhere)
DEVICE = 'cpu'  # Keep this as 'cpu' for reliability, or change to 'cuda' if you have a powerful NVIDIA GPU

def run_lama_reconstruction():
    # 1. Setup Environment and Copy Files
    print("Setting up environment...")
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    try:
        # Copy the image and mask into the temporary input directory
        shutil.copy(IMAGE_FILE, os.path.join(INPUT_DIR, IMAGE_FILE))
        shutil.copy(MASK_FILE, os.path.join(INPUT_DIR, MASK_FILE))
    except FileNotFoundError as e:
        print(f"Error: {e}. Ensure '{e.filename}' exists in the current directory.")
        return

    # 2. Define the CORRECTED IOPaint Command
    # We REMOVED the '--lama-config=lama_superresolution' flag.
    COMMAND = [
        "iopaint", "run",
        "--model=lama",
        f"--device={DEVICE}",
        f"--image={INPUT_DIR}",
        f"--mask={os.path.join(INPUT_DIR, MASK_FILE)}", # Tell it which mask to use
        f"--output={OUTPUT_DIR}",
    ]

    # 3. Execute the Command
    print(f"\nStarting LaMa reconstruction on {DEVICE}. This may take a few minutes...")
    try:
        # Run the command and capture output
        subprocess.run(COMMAND, check=True) 
        
        print(f"\n✅ Reconstruction complete!")
        print(f"Find your reconstructed image in the '{OUTPUT_DIR}' directory.")
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ A subprocess error occurred during IOPaint execution.")
        print("Please double-check your installation and dependencies.")

    except FileNotFoundError:
        print("\n❌ Error: The 'iopaint' command was not found.")
        print("Did you install it? Run: 'pip install iopaint'")


if __name__ == '__main__':
    run_lama_reconstruction()