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


def save_patch(args):
    patch, patch_filename = args
    patch_image = Image.fromarray(patch)
    patch_image.save(patch_filename)


def save_patches(image_paths: Path, output_dir, patch_size, format="jpg"):
    pool = Pool(8)

    # Use multiprocessing to save the patches in parallel
    for path in tqdm(
        list(image_paths.glob("*.png")), leave=False, desc="Creating patches"
    ):
        # print(f"Patchifying {path} ", end="")

        # Convert the PIL image to a NumPy array
        image_array = np.array(Image.open(path))

        # Get the dimensions of the image
        height, width, channels = image_array.shape
        # print(f"... Original shape: ({height}, {width})", end="")

        # Calculate the padding required to make the dimensions divisible by patch_size
        pad_height = (patch_size - (height % patch_size)) % patch_size
        pad_width = (patch_size - (width % patch_size)) % patch_size

        # Apply padding to the image
        image_array = np.pad(
            image_array, ((0, pad_height), (0, pad_width), (0, 0)), mode="constant"
        )

        # Get the new dimensions after padding
        new_height, new_width, channels = image_array.shape
        # print(f" ... Padded shape: ({new_height}, {new_width})", end="")

        # Calculate the number of patches in both dimensions
        num_patches_height = new_height // patch_size
        num_patches_width = new_width // patch_size

        assert new_height % patch_size == 0
        assert new_width % patch_size == 0

        # Create the output dir for this image
        image_patches_dir: Path = output_dir / path.stem
        image_patches_dir.mkdir(parents=True, exist_ok=True)

        counter = 0
        for i in range(num_patches_height):
            for j in range(num_patches_width):
                # Calculate the coordinates for the current patch
                top = i * patch_size
                left = j * patch_size
                bottom = (i + 1) * patch_size
                right = (j + 1) * patch_size

                # Split the image into patches using np.split
                patch = image_array[top:bottom, left:right]

                # Define a filename for the patch
                patch_filename = image_patches_dir / f"patch_{counter}.{format}"

                # Use multiprocessing to save the patch
                pool.apply_async(save_patch, args=((patch, patch_filename),))
                counter += 1

        # print(f" ... Created {counter} patches")

    # Close the multiprocessing pool and wait for all processes to complete
    pool.close()
    pool.join()


def main():
    original_path = Path(
        "/mnt/dromedary2/Projects/NovelVisionSystemsTeam/6_Datasets/6_superMacro/aligned_dataset"
    )
    output_path = Path("dataset/headquarter_dataset")
    shape = 64

    archives = [
        x
        for x in original_path.glob("*.rar")
        if ".part01" in x.stem or ".part" not in x.stem
    ]

    for archive in tqdm(archives):
        folder_out = output_path / "original" / archive.stem.split(".")[0]
        if not folder_out.exists():
            folder_out.mkdir(parents=True)
            # cmd = " ".join(
            #     [f'-ir!"{x}"' for x in ("*GT.*", "*eye.*", "*new.*", "*GT_align.*")]
            # )
            cmd = ""
            subprocess.run(
                f"7z -y x -o{str(folder_out.absolute())} {str(archive.absolute())} {cmd}",
                shell=True,
            )

        # files = itertools.chain(
        #     *[folder_out.rglob(x) for x in ("*GT.*", "*eye.*", "*new.*", "*GT_align.*")]
        # )
        # tmp_folder = folder_out / "tmp"
        # tmp_folder.mkdir(parents=True, exist_ok=True)
        # for file in tqdm(
        #     list(folder_out.rglob("*.*")), desc=f"Moving {folder_out.name}", leave=False
        # ):
        #     shutil.move(str(file), str(tmp_folder / f"{file.parent.stem}.png"))

        # patches_folder = output_path / f"patches_{shape}"
        # save_patches(tmp_folder, patches_folder, shape)
        # shutil.rmtree(str(folder_out))

    folders = set([x.parent for x in (output_path / "original").rglob("*.*")])
    folders.update([x.parent for x in (output_path / "original").rglob("*.*")])


    with tqdm(total=len(folders)) as pbar:
        with Pool(processes=os.cpu_count()) as pool:
            for f in folders:
                # create_new_dataset(f,output_path, pbar)
                pool.apply_async(create_new_dataset, args=((f,output_path / "link", pbar),))


def create_new_dataset(folder_path, output, pbar: tqdm):
    files: List[Path] = list(folder_path.glob("*.*"))
    files.sort(key=lambda x: x.stem)
    GT = None
    new = None
    for f in files:
        if "new." in f.stem:
            new = f
        elif "GT" in f.stem:
            GT = f
    folder_name = files[0].parent.stem
    files = set(files)
    if GT is None and new is None:
        folder_tmp = output / "eval" / folder_name
        folder_tmp.mkdir(parents=True)
    else:
        folder_tmp = output / "train" / folder_name
        folder_tmp.mkdir(parents=True)
        if GT is None:
            GT = new
        (folder_tmp / f"GT{GT.suffix}").symlink_to(GT.absolute())
        files.remove(GT)
        if new is not None:
            files.remove(new)

    for i,file in enumerate(files):
        name = f"{i}{file.suffix}"
        (folder_tmp / name).symlink_to(file.absolute())
    pbar.update(1)

if __name__ == "__main__":
    main()
