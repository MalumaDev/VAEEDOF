import os
from pathlib import Path

from PIL import Image
from torchvision import transforms as TF
from tqdm.auto import tqdm

path = Path("dataset/data/hardcases/hardcases_for_edge_blur_artifact")
out = Path("dataset/data/") / f"test_{path.name}"
out.mkdir(parents=True, exist_ok=True)

for folder in tqdm(path.iterdir()):
    if folder.is_dir():  # Check if it's a directory
        # Create output subdirectory for the current folder
        current_out_dir = out / folder.name
        current_out_dir.mkdir(parents=True, exist_ok=True)
        
        # Iterate through files in the current folder
        for file in folder.iterdir():
            if file.is_file():  # Ensure it's a file
                # Check if the filename contains the _idx_ pattern
                if "_idx_" in file.name:
                    # Extract the number from the filename
                    number = file.name.split("_idx_")[1].split(".")[0].split("_")[0]
                    file_out = current_out_dir / f"{number}{file.suffix}"
                    if file_out.exists():
                        continue
                    os.symlink(file.resolve(), file_out) 
                else:
                    others_dir = current_out_dir / "others"
                    others_dir.mkdir(parents=True, exist_ok=True)
                    os.symlink(file.resolve(), others_dir / file.name)