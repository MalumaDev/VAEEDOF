import io
from pathlib import Path
import random
from tqdm import tqdm
import webdataset as wds
from PIL import Image

def compress_to_jpg(image_pil, quality=95):
    buffer = io.BytesIO()
    image_pil.save(buffer, format="JPEG", quality=quality)

    return buffer.getvalue()


folders = ["dataset/data/headquarter_dataset/patches_1024","dataset/data/synthetic/patches_1024"]
files = list(Path("dataset/data/synthetic/patches_1024").rglob("*.*"))
files.extend(random.choices(list(Path("dataset/data/headquarter_dataset/patches_1024").rglob("*.*")),k=len(files)))
random.shuffle(files)
# for folder in folders:
#     files.extend(Path(folder).rglob("*.*"))
with wds.TarWriter("dest.tar") as sink, tqdm(total=len(files)) as pbar:
    for index, input in enumerate(files):
        pbar.set_description(f"{str(input)}")
        input = compress_to_jpg(Image.open(input))
        sink.write({
            "__key__": "sample%06d" % index,
            "input.jpg": input,
        })
        pbar.update()
