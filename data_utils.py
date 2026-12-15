import PIL.Image
import torchvision.transforms.functional as F
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _convert_image_to_rgb(image):
    return image.convert("RGB")


class SquarePad:
    def __init__(self, size):
        self.size = size

    def __call__(self, image):
        w, h = image.size
        max_wh = max(w, h)
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        return F.pad(image, [hp, vp, hp, vp], 0, "constant")


class TargetPad:
    def __init__(self, target_ratio, size):
        self.size = size
        self.target_ratio = target_ratio

    def __call__(self, image):
        w, h = image.size
        actual_ratio = max(w, h) / min(w, h)
        if actual_ratio < self.target_ratio:
            return image
        scaled_max_wh = max(w, h) / self.target_ratio
        hp = max(int((scaled_max_wh - w) / 2), 0)
        vp = max(int((scaled_max_wh - h) / 2), 0)
        return F.pad(image, [hp, vp, hp, vp], 0, "constant")


def squarepad_transform(dim=224):
    return Compose(
        [
            SquarePad(dim),
            Resize(dim, interpolation=PIL.Image.BICUBIC),
            CenterCrop(dim),
            _convert_image_to_rgb,
            ToTensor(),
            Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


def targetpad_transform(target_ratio=1.25, dim=224):
    return Compose(
        [
            TargetPad(target_ratio, dim),
            Resize(dim, interpolation=PIL.Image.BICUBIC),
            CenterCrop(dim),
            _convert_image_to_rgb,
            ToTensor(),
            Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )
