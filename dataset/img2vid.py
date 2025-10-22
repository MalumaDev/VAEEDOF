import os
from pathlib import Path
import subprocess
import tempfile
from tqdm import tqdm

# Specify the folder containing your images and the output video file
image_folders = Path("dataset/data/p_renders")
output = Path("dataset/data/p_renders_video")
output.mkdir(exist_ok=True, parents=True)


for image_folder in tqdm(list(image_folders.iterdir())):
    if not image_folder.is_dir():
        continue
    output_video = output / f"{image_folder.name}.mp4"

    if output_video.exists():
        continue


    # Get all .jpg files from the folder and sort them (if needed)
    image_files = sorted([f for f in image_folder.glob('*.jpg')])

    # Create a temporary text file to store the list of image paths
    with tempfile.NamedTemporaryFile(delete=False, mode='w', newline='', prefix='filelist_', suffix='.txt') as temp_file:
        # Write the file paths into the temporary file in the required format
        for img in image_files:
            temp_file.write(f"file '{str(img.absolute())}'\n")

    # Get the name of the temporary file
    temp_file_name = temp_file.name

    # Set the frame rate for the video (e.g., 30 frames per second)
    frame_rate = 30
    # Construct the ffmpeg command to combine images into a video
    command = [
        'ffmpeg',
        '-r', str(frame_rate),     
        "-f", "concat",
        "-safe", "0",      # Set the frame rate
        '-i', temp_file_name,  # Path to images (assuming images are named 0001.png, 0002.png, etc.)
        '-c:v', 'libx265',                       # Set the video codec to H.265 (HEVC)
        '-pix_fmt', 'yuv420p',                    # Set pixel format (required for compatibility)
        output_video
    ]

    # Run the command
    subprocess.run(command,stdout=subprocess.DEVNULL)

    os.remove(temp_file_name)

