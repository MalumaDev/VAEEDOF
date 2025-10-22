from pathlib import Path

from PIL import Image
from torchvision import transforms as TF
from tqdm import tqdm

path = Path("dataset/df2k_ost/train_original")
out = path.parent / "train"
out.mkdir(parents=True, exist_ok=True)
images = [x for x in path.glob("*") if x.is_file()]
N = 10
tfms = TF.Compose(
    [
        TF.RandomHorizontalFlip(),
        TF.RandomResizedCrop(512, (0.4, 0.9), (1, 1)),
    ]
)
for image in tqdm(images):
    name = image.stem
    image = Image.open(image)

    for n in range(N):
        new_image = tfms(image)
        new_image.save(out / f"{name}_{n}.jpg")
