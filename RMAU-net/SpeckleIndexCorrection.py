import numpy as np
import cv2
import os

def calculate_speckle_index(image):
    """
    Calculates the Speckle Index (SSI) = std / mean.
    """
    if np.mean(image) == 0:
        return 0
    return np.std(image) / np.mean(image)

def run_diagnostic():
    print("--- Starting Diagnostic Run ---")
    
    # 1. Check if files exist (Update these paths if necessary)
    # Using placeholders - replace these with your actual filenames
    input_path = r"E:\Speckle_reduction_DL\dataset\test\CAMUS\raw\patient0001_2CH_half_sequence.png" 
    output_path =r"E:\Speckle_reduction_DL\denoised_result.png"
    
    if not os.path.exists(input_path):
        print(f"Error: Could not find input file at {input_path}")
        return

    # 2. Load images
    img_in = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
    img_out = cv2.imread(output_path, cv2.IMREAD_GRAYSCALE)
    
    if img_in is None:
        print("Error: Failed to load input image (is it corrupted?)")
        return

    # 3. Calculate metrics
    ssi_in = calculate_speckle_index(img_in)
    ssi_out = calculate_speckle_index(img_out)
    
    # 4. Report findings
    print(f"Input Mean: {np.mean(img_in):.2f}, Std: {np.std(img_in):.2f}")
    print(f"Input SSI: {ssi_in:.4f}")
    
    if img_out is not None:
        print(f"Output Mean: {np.mean(img_out):.2f}, Std: {np.std(img_out):.2f}")
        print(f"Output SSI: {ssi_out:.4f}")
        print(f"Change: {((ssi_out - ssi_in) / ssi_in) * 100:.2f}%")
    else:
        print("Error: Output file not found. Ensure the model saved it.")

    print("--- Diagnostic Finished ---")

if __name__ == "__main__":
    try:
        run_diagnostic()
    except Exception as e:
        print(f"An unexpected error occurred: {e}")