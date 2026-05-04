import os
import sys
import argparse
import importlib.util

# Ensure CUDA devices are visible before importing torch-using libraries
os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1, 2, 3"


def import_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


current_dir = os.path.dirname(os.path.abspath(__file__))
sam2_image_path = os.path.join(current_dir, "sam2_image_optimized.py")
qwen3_vl_path = os.path.join(current_dir, "qwen3_vl.py")

if not os.path.exists(sam2_image_path) or not os.path.exists(qwen3_vl_path):
    print(f"Error: Could not find scripts at {sam2_image_path} or {qwen3_vl_path}")
    sys.exit(1)

print("Loading modules... (this may take a moment to load models)")
sam2_image = import_module_from_path("sam2_image", sam2_image_path)
qwen3_vl = import_module_from_path("qwen3_vl", qwen3_vl_path)


def run_pipeline(seq, text_only=False):
    print(f"\n{'=' * 50}")
    print(f"=== Starting Pipeline for Sequence {seq} ===")
    print(f"{'=' * 50}\n")

    if not text_only:
        print("--- Step 1: Running SAM2 Image Processing (Segmentation & Cropping) ---")
        try:
            sam2_image.process_sequence(seq)
        except Exception as e:
            print(f"Error in SAM2 step: {e}")
            return
    else:
        print("--- Step 1: Skipping SAM2 (text-only mode) ---")

    print("\n--- Step 2: Running Qwen3-VL Description Generation ---")
    try:
        qwen3_vl.process_sequence(seq)
    except Exception as e:
        print(f"Error in Qwen3-VL step: {e}")
        return

    print(f"\n=== Pipeline for Sequence {seq} Completed Successfully ===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the WildTrack segmentation and text description pipeline."
    )
    parser.add_argument(
        "seqs",
        metavar="S",
        type=str,
        nargs="+",
        help="Sequence numbers to process (use 0 or 'all' for WildTrack)",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Skip SAM2 and only generate text from existing masked frames.",
    )
    args = parser.parse_args()

    seq_list = []
    if "all" in args.seqs:
        seq_list = [0]
    else:
        for s in args.seqs:
            try:
                seq_list.append(int(s))
            except ValueError:
                print(f"Warning: Skipping invalid sequence '{s}'")

    for seq in seq_list:
        run_pipeline(seq, text_only=args.text_only)
