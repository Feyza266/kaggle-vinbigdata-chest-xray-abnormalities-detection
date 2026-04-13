import os
from typing import Tuple, Dict, Union, List
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.ops.boxes import batched_nms
from tqdm import tqdm
from ensemble_boxes import *
from prepare_data import read_xray

def get_bbox_nms(df, image_id, iou_threshold=0.4):
    image_df = df[df.image_id == image_id]
    boxes = torch.as_tensor(image_df[["x_min", "y_min", "x_max", "y_max"]].to_numpy(), dtype=torch.float32)
    idx = torch.as_tensor(image_df["class_id"].to_numpy(), dtype=torch.int64)
    scores = torch.ones(idx.size(), dtype=torch.float32)
    keep = batched_nms(boxes, scores, idx, iou_threshold=iou_threshold)
    return boxes[keep], idx[keep]

def get_bbox_nms_v2(df, image_id, iou_threshold=0.4, skip_box_thr=0.0):
    image_df = df[df.image_id == image_id]
    boxes = image_df[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
    idx = image_df["class_id"].to_numpy()
    scores = np.ones(len(idx), dtype=np.float32)

    boxes_max = np.max(boxes) if len(boxes) > 0 else 1.0
    boxes_normalized = boxes / boxes_max

    boxes_nms, _, labels_nms = non_maximum_weighted(
        [boxes_normalized], [scores], [idx], weights=None, iou_thr=iou_threshold, skip_box_thr=skip_box_thr
    )
    boxes_nms *= boxes_max
    return boxes_nms, labels_nms

def get_bbox_wbf(df, image_id, iou_threshold=0.6, skip_box_thr=0.0):
    image_df = df[df.image_id == image_id]
    boxes = image_df[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
    idx = image_df["class_id"].to_numpy()
    scores = np.ones(len(idx), dtype=np.float32)

    boxes_max = np.max(boxes) if len(boxes) > 0 else 1.0
    boxes_normalized = boxes / boxes_max

    boxes_wbf, _, labels_wbf = weighted_boxes_fusion(
        [boxes_normalized], [scores], [idx], weights=None, iou_thr=iou_threshold, skip_box_thr=skip_box_thr
    )
    boxes_wbf *= boxes_max
    return boxes_wbf, labels_wbf

class XrayFindingDataset(Dataset):
    def __init__(self, dataset_dir="dataset-jpg", transform=None):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.transform = transform
        self.csv_path = os.path.join(self.dataset_dir, "train.csv")
        self.load_train_csv()

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.train_df.iloc[index]
        image_id, label = row["image_id"], row["label"]
        image_path = os.path.join(self.dataset_dir, "train", image_id + ".jpg")
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image=image)["image"]
        else:
            image = A.Compose([A.Normalize(), ToTensorV2()])(image=image)["image"]

        return image, torch.as_tensor(label)

    def __len__(self) -> int:
        return len(self.train_df)

    def load_train_csv(self):
        self.train_df = pd.read_csv(self.csv_path, usecols=["image_id", "class_name"])
        self.train_df["label"] = np.where(self.train_df["class_name"] == "No finding", 0, 1)
        self.train_df.drop(columns=["class_name"], inplace=True)
        self.train_df.drop_duplicates(inplace=True)

class XrayDetectionDataset(Dataset):
    def __init__(self, dataset_dir="dataset-jpg", transform=None, bboxes_yxyx=True):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.transform = transform
        self.csv_path = os.path.join(self.dataset_dir, "train.csv")
        self.bboxes_yxyx = bboxes_yxyx
        self.load_train_csv()

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, str]]:
        image, bboxes, labels = self.load_image_boxes_labels(index)
        image_id = self.image_ids[index]

        if self.transform:
            sample = self.transform(image=image, bboxes=bboxes, labels=labels)
            # Kutu silinirse tekrar dene (Orijinal mantık)
            while len(sample["bboxes"]) < 1:
                sample = self.transform(image=image, bboxes=bboxes, labels=labels)
        else:
            sample = A.Compose([A.Normalize(), ToTensorV2()])(image=image, bboxes=bboxes, labels=labels)

        sample["bboxes"] = torch.as_tensor(sample["bboxes"], dtype=torch.float32)
        sample["labels"] = torch.as_tensor(sample["labels"], dtype=torch.int64)
        sample["image_id"] = image_id

        if self.bboxes_yxyx and len(sample["bboxes"]) > 0:
            # xyxy -> yxyx (EfficientDet için)
            sample["bboxes"] = sample["bboxes"][:, [1, 0, 3, 2]]

        return sample

    def __len__(self) -> int:
        return len(self.image_ids)

    def load_image_boxes_labels(self, index: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        image_id = self.image_ids[index]
        image_path = os.path.join(self.dataset_dir, "train", image_id + ".jpg")
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        records = self.train_data[image_id]
        bboxes = records[:, 1:]
        labels = records[:, 0] + 1 # 0-13 -> 1-14
        return image, bboxes, labels

    def preprocess_df(self):
        self.train_df = pd.read_csv(self.csv_path, usecols=["image_id", "class_id", "x_min", "y_min", "x_max", "y_max"])
        self.train_df.drop(self.train_df[self.train_df.class_id == 14].index, inplace=True)
        self.train_df.reset_index(drop=True, inplace=True)
        self.train_df = self.train_df.astype({"class_id": "float32", "x_min": "float32", "y_min": "float32", "x_max": "float32", "y_max": "float32"})

    def filter_extreme_bbox(self):
        self.train_df["bbox_area"] = (self.train_df.x_max - self.train_df.x_min) * (self.train_df.y_max - self.train_df.y_min)
        self.train_df = self.train_df[self.train_df.bbox_area < 500_000].copy()

    def load_train_csv(self):
        self.preprocess_df()
        self.filter_extreme_bbox()
        self.image_ids = self.train_df.image_id.unique()
        self.train_data = {img_id: group[["class_id", "x_min", "y_min", "x_max", "y_max"]].values 
                          for img_id, group in self.train_df.groupby("image_id")}

# --- NMS/WBF Dataset Sınıfları (Pandas append hatası düzeltildi) ---

class XrayDetectionNmsDataset(XrayDetectionDataset):
    def load_train_csv(self):
        self.preprocess_df()
        self.filter_extreme_bbox()
        self.image_ids = self.train_df.image_id.unique()

        processed_rows = []
        for image_id in tqdm(self.image_ids, desc="Processing bbox nms"):
            boxes, class_ids = get_bbox_nms(self.train_df, image_id)
            for box, class_id in zip(boxes, class_ids):
                processed_rows.append({
                    "image_id": image_id, "class_id": float(class_id),
                    "x_min": float(box[0]), "y_min": float(box[1]),
                    "x_max": float(box[2]), "y_max": float(box[3])
                })
        self.train_df = pd.DataFrame(processed_rows)
        self.train_data = {img_id: group[["class_id", "x_min", "y_min", "x_max", "y_max"]].values 
                          for img_id, group in self.train_df.groupby("image_id")}

# Benzer düzeltme NmsDataset_V2 ve WbfDataset için de uygulandı
class XrayDetectionNmsDataset_V2(XrayDetectionDataset):
    def load_train_csv(self):
        self.preprocess_df()
        self.filter_extreme_bbox()
        self.image_ids = self.train_df.image_id.unique()
        processed_rows = []
        for image_id in tqdm(self.image_ids, desc="Processing bbox nms_v2"):
            boxes, class_ids = get_bbox_nms_v2(self.train_df, image_id)
            for box, class_id in zip(boxes, class_ids):
                processed_rows.append({"image_id": image_id, "class_id": class_id, "x_min": box[0], "y_min": box[1], "x_max": box[2], "y_max": box[3]})
        self.train_df = pd.DataFrame(processed_rows)
        self.train_data = {img_id: group[["class_id", "x_min", "y_min", "x_max", "y_max"]].values for img_id, group in self.train_df.groupby("image_id")}

class XrayDetectionWbfDataset(XrayDetectionDataset):
    def load_train_csv(self):
        self.preprocess_df()
        self.filter_extreme_bbox()
        self.image_ids = self.train_df.image_id.unique()
        processed_rows = []
        for image_id in tqdm(self.image_ids, desc="Processing bbox wbf"):
            boxes, class_ids = get_bbox_wbf(self.train_df, image_id)
            for box, class_id in zip(boxes, class_ids):
                processed_rows.append({"image_id": image_id, "class_id": class_id, "x_min": box[0], "y_min": box[1], "x_max": box[2], "y_max": box[3]})
        self.train_df = pd.DataFrame(processed_rows)
        self.train_data = {img_id: group[["class_id", "x_min", "y_min", "x_max", "y_max"]].values for img_id, group in self.train_df.groupby("image_id")}

# Test Dataset Sınıfları (Aynen Korundu)
class XrayTestDataset(Dataset):
    def __init__(self, dataset_dir="dataset", image_ids=None, transform=None):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.testset_dir = os.path.join(self.dataset_dir, "test")
        self.transform = transform
        self.image_ids = image_ids if image_ids is not None else os.listdir(self.testset_dir)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, str, int, int]:
        image_id = self.image_ids[index]
        image_path = os.path.join(self.testset_dir, image_id)
        image = read_xray(image_path, downscale_factor=1)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        h, w, _ = image.shape
        if self.transform: image = self.transform(image=image)["image"]
        else: image = A.Compose([A.Normalize(), ToTensorV2()])(image=image)["image"]
        return image, image_id, h, w

    def __len__(self) -> int: return len(self.image_ids)