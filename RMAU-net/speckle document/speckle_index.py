import numpy as np
import cv2
import os

def calculate_speckle_index(image):
    """
    Calculates Speckle Index: SI = standard_deviation / mean.
    Calculated across the entire image array.
    """
    # Convert image to float32 to prevent any overflow/precision issues
    img_float = image.astype(np.float32)
    
    mean = np.mean(img_float)
    std_dev = np.std(img_float)
    
    if mean == 0:
        return 0
    return std_dev / mean

def process_full_images(folder_path):
    """
    Iterates through a folder and calculates the Speckle Index 
    for the entire layout of each image.
    """
    results = {}
    
    # Check if folder exists
    if not os.path.exists(folder_path):
        print(f"Error: The folder '{folder_path}' does not exist.")
        return results

    print("Processing folder for full-image Speckle Index...\n")
    
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            file_path = os.path.join(folder_path, filename)
            
            # Read image in grayscale
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            
            if img is not None:
                # Calculate metric on the entire image array
                si = calculate_speckle_index(img)
                results[filename] = si
                print(f"File: {filename} | Full Image Speckle Index: {si:.4f}")
            else:
                print(f"Warning: Could not read {filename}")
    
    return results

# --- SETUP YOUR INPUT HERE ---
# Provide the folder path containing your PGT images
folder = r'E:\Speckle_reduction_DL\speckle document\pgt_images\Thyroid' 

# Run the process
stats = process_full_images(folder)