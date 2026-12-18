import os

def rename_files_to_match(orig_root, pgt_root, ramu_root):
    dataset_classes = ["CAMUS", "Nerve", "Thyroid"]
    
    for cls in dataset_classes:
        orig_dir = os.path.join(orig_root, cls)
        pgt_dir = os.path.join(pgt_root, cls)
        ramu_dir = os.path.join(ramu_root, cls)
        
        # Verify all target directories exist before doing anything
        if not (os.path.exists(orig_dir) and os.path.exists(pgt_dir) and os.path.exists(ramu_dir)):
            print(f"Skipping class {cls}: One or more directories do not exist.")
            continue
            
        # Get sorted lists of images from each folder
        orig_files = sorted([f for f in os.listdir(orig_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        pgt_files = sorted([f for f in os.listdir(pgt_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        ramu_files = sorted([f for f in os.listdir(ramu_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        # Safety check: ensure the count matches up
        if not (len(orig_files) == len(pgt_files) == len(ramu_files)):
            print(f"\n[WARNING] File count mismatch for {cls}!")
            print(f"Originals: {len(orig_files)} | PGT: {len(pgt_files)} | RAMU: {len(ramu_files)}")
            print("Skipping this class to prevent misaligning your data. Fix counts first.")
            continue
            
        print(f"\nRenaming files for class: {cls} ({len(orig_files)} files total)...")
        
        # Perform the renaming mapping step-by-step
        for i in range(len(orig_files)):
            target_name = orig_files[i]  # This is the master filename we want
            
            # 1. Rename the PGT file if it doesn't already match
            if pgt_files[i] != target_name:
                old_pgt_path = os.path.join(pgt_dir, pgt_files[i])
                new_pgt_path = os.path.join(pgt_dir, target_name)
                os.rename(old_pgt_path, new_pgt_path)
                
            # 2. Rename the RAMU file if it doesn't already match
            if ramu_files[i] != target_name:
                old_ramu_path = os.path.join(ramu_dir, ramu_files[i])
                new_ramu_path = os.path.join(ramu_dir, target_name)
                os.rename(old_ramu_path, new_ramu_path)
                
        print(f"Successfully synchronized filenames for {cls}!")

# --- CONFIGURE YOUR PATHS HERE ---
ORIGINAL_DIR = r"E:\Speckle_reduction_DL\speckle document\input_images"
PGT_DIR      = r"E:\Speckle_reduction_DL\speckle document\pgt_images"
RAMU_DIR     = r"E:\Speckle_reduction_DL\speckle document\output_images"

rename_files_to_match(ORIGINAL_DIR, PGT_DIR, RAMU_DIR)