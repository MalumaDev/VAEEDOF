from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
import shutil
import subprocess
from multiprocessing import Pool
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image
from tqdm import trange
from tqdm.auto import tqdm


def save_patch(patch, patch_filename):
    patch_image = Image.fromarray(patch.astype(np.uint8))
    patch_image.save(patch_filename, quality=100)


# def save_patches(image_paths, output_dir, patch_size, pool, format="png"):
#     image_paths = Path(image_paths)
#     output_dir = Path(output_dir)

#     # Create the output dir for this image
#     image_patches_dir: Path = output_dir / image_paths.stem

#     if image_patches_dir.exists():
#         return

#     image_patches_dir.mkdir(parents=True, exist_ok=True)

#     files = {"GT":None,"files":[]}
#     for file in image_paths.glob("*.*"):
#         if "GT" in file.stem:
#             files["GT"] = file
#         elif files["GT"] is None and "new." in file.stem:
#             files["GT"] = file
#         else:
#             files["files"].append(file)
#     if files["GT"] is None:
#         shutil.rmtree(image_patches_dir)
#         return
#     files = files["files"] + [files["GT"]]
    
#     images = [np.array(Image.open(f).convert("RGB")) for f in files]

#     height, width, channels = images[0].shape

#     # Calculate the number of patches in both dimensions
#     num_patches_height = height // patch_size
#     num_patches_width = width // patch_size

#     counter = 0
#     for i in range(num_patches_height):
#         for j in range(num_patches_width):
#                 # Calculate the coordinates for the current patch
#                 top = i * patch_size
#                 left = j * patch_size
#                 bottom = (i + 1) * patch_size
#                 right = (j + 1) * patch_size
#                 if right > width or bottom > height:
#                     continue
                
#                 patches = np.zeros((patch_size, patch_size * len(images), channels))
#                 for k,img in enumerate(images):
#                     patches[:,patch_size * k:patch_size * (k+1):] = img[top:bottom, left:right]

#                 # Define a filename for the patch
#                 patch_filename = image_patches_dir / f"{counter:05d}.{format}"

#                 # pool.apply_async(save_patch,patches,str(patch_filename))
#                 pool.apply_async(save_patch, args=(patches, patch_filename))

#                 counter += 1

def open_and_convert_image(image_path):
    """Helper function to open and convert an image to RGB."""
    return np.array(Image.open(image_path).convert("RGB"))

def save_patches(image_paths, output_dir, patch_size, pool, format="jpg"):
    image_paths = Path(image_paths)
    output_dir = Path(output_dir)

    stride = patch_size // 2

    # Create the output dir for this image
    image_patches_dir: Path = output_dir / image_paths.stem

    if image_patches_dir.exists():
        return

    image_patches_dir.mkdir(parents=True, exist_ok=True)

    files = {"GT": None, "files": []}
    for file in image_paths.glob("*.*"):
        if "GT" in file.stem:
            files["GT"] = file
        elif files["GT"] is None and "new." in file.stem:
            files["GT"] = file
        else:
            files["files"].append(file)
    if files["GT"] is None:
        shutil.rmtree(image_patches_dir)
        return
    files = files["files"] + [files["GT"]]
    
    # images = [np.array(Image.open(f).convert("RGB")) for f in files]

    with ThreadPoolExecutor(10) as executor:
        images = list(executor.map(open_and_convert_image, files))

    height, width, channels = images[0].shape

    # Calculate the number of patches in both dimensions with stride
    num_patches_height = (height - patch_size) // stride + 1
    num_patches_width = (width - patch_size) // stride + 1

    counter = 0
    for i in range(num_patches_height):
        for j in range(num_patches_width):
            # Calculate the coordinates for the current patch
            top = i * stride
            left = j * stride
            bottom = top + patch_size
            right = left + patch_size
            
            # Ensure the patch is within image bounds
            if right > width or bottom > height:
                continue

            patches = np.zeros((patch_size, patch_size * len(images), channels))
            for k, img in enumerate(images):
                patches[:, patch_size * k : patch_size * (k + 1), :] = img[top:bottom, left:right]

            # Define a filename for the patch
            patch_filename = image_patches_dir / f"{counter:05d}.{format}"

            # pool.apply_async(save_patch, patches, str(patch_filename))
            pool.apply_async(save_patch, args=(patches, patch_filename))

            counter += 1



def main():
    original_path = Path(
        "dataset/data/synthetic"
    )
    output_path = Path("/home/l50045244/8TB/datasets/synthetic")
    shape = 1024
    format = "jpg"

    # archives = [
    #     x
    #     for x in original_path.glob("*.zip")
    #     if ".part01." in x.name or ".part001." in x.name or ".part" not in x.stem
    # ]

    # for archive in tqdm(archives):
    #     folder_out = output_path / "original" / archive.stem.split(".")[0]
    #     if not folder_out.exists():
    #         folder_out.mkdir(parents=True)
    #         # cmd = " ".join(
    #         #     [f'-ir!"{x}"' for x in ("*GT.*", "*eye.*", "*new.*", "*GT_align.*")]
    #         # )
    #         cmd = ""
    #         subprocess.run(
    #             f"7z -y x -o{str(folder_out.absolute())} {str(archive.absolute())} {cmd}",
    #             shell=True,
    #         )

    patches_out = output_path / f"patches_{shape}"
    folders = set([f.parent for f in (output_path / "p_renders").rglob("*.*")])
    sorted(folders, key=lambda x: x.stem, reverse=True)
    # with tqdm(total=len(folders)) as pbar:
    with Pool(processes=10) as pool:
        for folder in tqdm(folders):
            save_patches(folder,output_dir=str(patches_out), patch_size=shape,format=format,pool=pool)
                # pbar.update()
            # do something with `result`
            # for folder in folders:
            #     pool.apply_async(save_patches,args=(str(folder), str(output_path / f"patches_{shape}"), shape),error_callback= lambda e: print(e, flush=True)).get()
            #     # save_patches(folder, output_path / f"patches_{shape}", shape, pbar)

if __name__ == "__main__":
    main()
