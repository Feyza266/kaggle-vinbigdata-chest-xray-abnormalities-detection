import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Subset, ConcatDataset
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

# Kendi yazdığın dataset sınıflarını import ediyoruz
from dataset import (
    XrayFindingDataset,
    NIHFindingDataset,
    XrayDetectionDataset,
    XrayTestDataset,
    XrayTestEnsembleDataset,
    XrayDetectionNmsDataset,
    XrayDetectionNmsDataset_V2,
    XrayDetectionWbfDataset,
    XrayDetectionAllDataset,
    XrayDetectionAllNmsDataset,
    XrayDetectionAllNmsDataset_V2,
    XrayDetectionAllWbfDataset,
)

class XrayFindingDataModule(pl.LightningDataModule):
    def __init__(self, dataset_dir="dataset-jpg", fold_splits=10, fold_index=0, 
                 batch_size=32, num_workers=2, image_size=512):
        super().__init__()
        self.save_hyperparameters()
        self.dataset_dir = dataset_dir
        self.fold_splits = fold_splits
        self.fold_index = fold_index
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.resize_height = image_size
        self.resize_width = image_size

    def setup(self, stage=None):
        # Tüm veri setini yüklüyoruz
        full_train_ds = XrayFindingDataset(self.dataset_dir, transform=self.get_train_transform())
        full_valid_ds = XrayFindingDataset(self.dataset_dir, transform=self.get_valid_transform())

        # Fold ayırma işlemi
        self.train_df = full_train_ds.train_df
        train_idx, valid_idx = self.make_fold_index(n_splits=self.fold_splits, fold_index=self.fold_index)

        self.train_dataset = Subset(full_train_ds, train_idx)
        self.valid_dataset = Subset(full_valid_ds, valid_idx)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, 
                          num_workers=self.num_workers, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size, shuffle=False, 
                          num_workers=self.num_workers, pin_memory=True)

    def get_train_transform(self):
        return A.Compose([
            A.Resize(height=self.resize_height, width=self.resize_width),
            A.RandomScale(scale_limit=(-0.9, 1.0), p=1.0),
            A.PadIfNeeded(min_height=self.resize_height, min_width=self.resize_width, 
                          border_mode=cv2.BORDER_CONSTANT, value=0, p=1.0),
            A.RandomCrop(height=self.resize_height, width=self.resize_width, p=1.0),
            A.RandomBrightnessContrast(p=0.8),
            A.ChannelDropout(p=0.5),
            A.OneOf([A.MotionBlur(p=0.5), A.MedianBlur(p=0.5), A.GaussianBlur(p=0.5), A.GaussNoise(p=0.5)], p=0.5),
            A.HorizontalFlip(p=0.5),
            A.Normalize(),
            ToTensorV2(),
        ])

    def get_valid_transform(self):
        return A.Compose([
            A.Resize(height=self.resize_height, width=self.resize_width),
            A.Normalize(),
            ToTensorV2(),
        ])

    def make_fold_index(self, n_splits=10, fold_index=0):
        print(f"Fold splits: {n_splits} | Fold index: {fold_index}")
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        # StratifiedKFold'u listeye çevirip istenen fold'u çekiyoruz
        folds = list(skf.split(self.train_df.image_id, self.train_df.label))
        return folds[fold_index]

class XrayFindingConcatDataModule(XrayFindingDataModule):
    def __init__(self, dataset_dir="dataset-jpg", dataset_nih_dir="dataset-nih", **kwargs):
        super().__init__(dataset_dir=dataset_dir, **kwargs)
        self.dataset_nih_dir = dataset_nih_dir
        print("Train on VBD & NIH Chest X-Rays Concat Dataset")

    def setup(self, stage=None):
        # VBD ve NIH verilerini ayrı ayrı hazırlayıp birleştiriyoruz
        train_vbd = XrayFindingDataset(self.dataset_dir, transform=self.get_train_transform())
        valid_vbd = XrayFindingDataset(self.dataset_dir, transform=self.get_valid_transform())
        
        # Fold ayırma (VBD üzerinden)
        self.train_df = train_vbd.train_df
        train_vbd_idx, valid_vbd_idx = self.make_fold_index(n_splits=self.fold_splits, fold_index=self.fold_index)

        train_vbd_sub = Subset(train_vbd, train_vbd_idx)
        valid_vbd_sub = Subset(valid_vbd, valid_vbd_idx)

        train_nih = NIHFindingDataset(self.dataset_nih_dir, transform=self.get_train_transform())

        self.train_dataset = ConcatDataset([train_vbd_sub, train_nih])
        self.valid_dataset = valid_vbd_sub

class XrayDetectionDataModule(pl.LightningDataModule):
    def __init__(self, dataset_dir="dataset-jpg", fold_splits=10, fold_index=0, 
                 batch_size=32, num_workers=2, image_size=512, valid_filter=False):
        super().__init__()
        self.save_hyperparameters()
        self.dataset_dir = dataset_dir
        self.fold_splits = fold_splits
        self.fold_index = fold_index
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.resize_height = image_size
        self.resize_width = image_size
        self.valid_filter = valid_filter

    def setup(self, stage=None):
        # Dataset sınıfını alt sınıflar (NMS, WBF) kendi setup'larında ezecek
        ds_class = XrayDetectionDataset
        self._load_datasets(ds_class)

    def _load_datasets(self, ds_class):
        full_train_ds = ds_class(self.dataset_dir, transform=self.get_train_transform())
        # Validasyon için filtre isteniyorsa aynı sınıfı, istenmiyorsa düz DetectionDataset'i kullanıyoruz
        valid_ds_class = ds_class if self.valid_filter else XrayDetectionDataset
        full_valid_ds = valid_ds_class(self.dataset_dir, transform=self.get_valid_transform())

        self.image_ids = full_train_ds.image_ids
        self.most_class_ids = full_train_ds.most_class_ids
        train_idx, valid_idx = self.make_fold_index(n_splits=self.fold_splits, fold_index=self.fold_index)

        self.train_dataset = Subset(full_train_ds, train_idx)
        self.valid_dataset = Subset(full_valid_ds, valid_idx)

    def make_fold_index(self, n_splits=10, fold_index=0):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        folds = list(skf.split(self.image_ids, self.most_class_ids))
        return folds[fold_index]

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, 
                          num_workers=self.num_workers, pin_memory=True, collate_fn=self.make_batch)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size, shuffle=False, 
                          num_workers=self.num_workers, pin_memory=True, collate_fn=self.make_batch)

    def make_batch(self, samples):
        return {
            "image": torch.stack([s["image"] for s in samples]),
            "bboxes": [s["bboxes"] for s in samples],
            "labels": [s["labels"] for s in samples],
            "image_id": [s["image_id"] for s in samples],
        }

    def get_train_transform(self):
        return A.Compose([
            A.Resize(height=self.resize_height, width=self.resize_width),
            A.RandomScale(scale_limit=(-0.9, 1.0), p=1.0),
            A.PadIfNeeded(min_height=self.resize_height, min_width=self.resize_width, 
                          border_mode=cv2.BORDER_CONSTANT, value=0, p=1.0),
            A.RandomCrop(height=self.resize_height, width=self.resize_width, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.Normalize(),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]))

    def get_valid_transform(self):
        return A.Compose([
            A.Resize(height=self.resize_height, width=self.resize_width),
            A.Normalize(),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]))

# --- NMS / WBF Özel DataModule'leri (Senin orijinal yapın) ---

class XrayDetectionNmsDataModule(XrayDetectionDataModule):
    def setup(self, stage=None):
        self._load_datasets(XrayDetectionNmsDataset)

class XrayDetectionNmsDataModule_V2(XrayDetectionDataModule):
    def setup(self, stage=None):
        self._load_datasets(XrayDetectionNmsDataset_V2)

class XrayDetectionWbfDataModule(XrayDetectionDataModule):
    def setup(self, stage=None):
        self._load_datasets(XrayDetectionWbfDataset)

class XrayDetectionAllNmsDataModule(XrayDetectionDataModule):
    def setup(self, stage=None):
        self._load_datasets(XrayDetectionAllNmsDataset)

# --- Test DataModule (Tahmin aşaması için) ---

class XrayTestDataModule(pl.LightningDataModule):
    def __init__(self, dataset_dir="dataset-jpg", image_ids=None, batch_size=32, num_workers=2, image_size=512):
        super().__init__()
        self.save_hyperparameters()
        self.dataset_dir = dataset_dir
        self.image_ids = image_ids
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.resize_size = image_size

    def setup(self, stage=None):
        self.test_dataset = XrayTestDataset(
            dataset_dir=self.dataset_dir,
            image_ids=self.image_ids,
            transform=self.get_test_transform()
        )

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

    def get_test_transform(self):
        return A.Compose([
            A.Resize(height=self.resize_size, width=self.resize_size),
            A.Normalize(),
            ToTensorV2(),
        ])