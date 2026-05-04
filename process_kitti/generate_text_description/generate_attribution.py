import os
import sys
import importlib.util
import argparse

# Ensure CUDA devices are visible before importing torch-using libraries
# Combine requirements: SAM2 default (1) and Qwen (0,1). Using 0,1 covers both.
os.environ['CUDA_VISIBLE_DEVICES'] = '0, 1, 2, 3'

def import_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

# Import the modules
# Assuming this script is in the same directory as sam2_image.py and qwen3-vl.py
current_dir = os.path.dirname(os.path.abspath(__file__))
sam2_image_path = os.path.join(current_dir, "sam2_image.py")
qwen3_vl_path = os.path.join(current_dir, "qwen3-vl.py")

if not os.path.exists(sam2_image_path) or not os.path.exists(qwen3_vl_path):
    print(f"Error: Could not find scripts at {sam2_image_path} or {qwen3_vl_path}")
    sys.exit(1)

print("Loading modules... (this may take a moment to load models)")
sam2_image = import_module_from_path("sam2_image", sam2_image_path)
qwen3_vl = import_module_from_path("qwen3_vl", qwen3_vl_path)

def run_pipeline(seq):
    print(f"\n{'='*50}")
    print(f"=== Starting Pipeline for Sequence {seq} ===")
    print(f"{'='*50}\n")
    
    print(f"--- Step 1: Running SAM2 Image Processing (Segmentation & Cropping) ---")
    try:
        sam2_image.process_sequence(seq)
    except Exception as e:
        print(f"Error in SAM2 step: {e}")
        return

    print(f"\n--- Step 2: Running Qwen3-VL Description Generation ---")
    try:
        qwen3_vl.process_sequence(seq)
    except Exception as e:
        print(f"Error in Qwen3-VL step: {e}")
        return
    
    print(f"\n=== Pipeline for Sequence {seq} Completed Successfully ===\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the image processing and description generation pipeline.")
    parser.add_argument("seqs", metavar="S", type=str, nargs="+", help="Sequence numbers to process (e.g., 1 2 3 or 'all')")
    args = parser.parse_args()

    seq_list = []
    if "all" in args.seqs:
        base_path = "/mnt/datasets/djy/KITTI/data_tracking_image_2/training/image_02/"
        if os.path.exists(base_path):
            # Get all subdirectories that consist of digits
            dirs = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d)) and d.isdigit()]
            seq_list = sorted([int(d) for d in dirs])
            print(f"Found 'all' specifier. Processing sequences: {seq_list}")
        else:
            print(f"Error: Directory {base_path} not found.")
            sys.exit(1)
    else:
        # Convert valid integer strings to integers
        for s in args.seqs:
            try:
                seq_list.append(int(s))
            except ValueError:
                print(f"Warning: Skipping invalid sequence '{s}'")

    for seq in seq_list:
        run_pipeline(seq)
