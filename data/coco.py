"""
COCO2014数据加载（固定500采样）
"""

import os
import json
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class COCOCaptionDataset(Dataset):
    def __init__(
        self,
        root: str,
        ann_file: str,
        image_dir: str,
        transform=None,
        sample_size: int = None,
        seed: int = 42
    ):
        self.root = root
        self.image_dir = os.path.join(root, image_dir)
        ann_path = os.path.join(root, ann_file)

        with open(ann_path) as f:
            data = json.load(f)

        self.images = {img['id']: img for img in data['images']}
        self.image_captions = {}
        for ann in data['annotations']:
            img_id = ann['image_id']
            self.image_captions.setdefault(img_id, []).append(ann['caption'])

        self.image_ids = list(self.image_captions.keys())

        if sample_size and sample_size < len(self.image_ids):
            random.seed(seed)
            self.image_ids = random.sample(self.image_ids, sample_size)

        # 注意：这里输出的是未经 CLIPProcessor 处理的 224 resize 归一化像素，
        # 真正送入视觉编码器前会在 runner 里用 CLIPImageProcessor 再处理一遍（覆盖到模型期望的分辨率与归一化）
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]

        img_path = os.path.join(self.image_dir, img_info['file_name'])
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        return {
            'image': image,
            'image_id': img_id,
            'captions': self.image_captions[img_id]
        }


# 在 data/coco.py 末尾增加（如果你已经有同名函数，可覆盖成下面这个签名）
from torch.utils.data import DataLoader

def get_coco_val_loader(config, sample: bool = True, batch_size: int = 1, num_workers: int = 2):
    """
    从 configs/default.yaml 读取 val 集路径与采样配置，构造 DataLoader。
    依赖你已有的 COCOCaptionDataset 返回: {'image': Tensor, 'image_id': int, 'captions': List[str]}
    """
    root = config["data"]["coco_root"]
    ann  = config["data"]["val_ann"]
    imgd = config["data"]["val_images"]

    sample_size = None
    seed = 42
    if sample:
        sample_size = int(config["data"].get("val_sample_size", 500))
        seed = int(config["data"].get("val_sample_seed", 42))

    dataset = COCOCaptionDataset(
        root=root,
        ann_file=ann,
        image_dir=imgd,
        sample_size=sample_size,
        seed=seed
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    return loader
