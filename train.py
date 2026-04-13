from argparse import ArgumentParser
import os

import pytorch_lightning as pl
from pytorch_lightning.loggers import NeptuneLogger
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint

from timm.models.efficientnet import default_cfgs
from efficientnet_pytorch import EfficientNet

from datamodule import (
    XrayFindingDataModule,
    XrayFindingConcatDataModule,
    XrayDetectionDataModule,
    XrayDetectionNmsDataModule,
    XrayDetectionNmsDataModule_V2,
    XrayDetectionWbfDataModule,
    XrayDetectionAllDataModule,
    XrayDetectionAllNmsDataModule,
    XrayDetectionAllNmsDataModule_V2,
    XrayDetectionAllWbfDataModule,
)
from models import XrayClassifier, XrayDetector
from evaluator import XrayEvaluator, ZFTurboEvaluator

def main():
    # ----------
    # seed
    # ----------
    pl.seed_everything(0)

    # ----------
    # args (Burası tamamen senin orijinal listen)
    # ----------
    parser = ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--mode", choices=["classification", "detection", "detection_all"])
    parser.add_argument("--clf_dataset", default="vbd", choices=["vbd", "concat"])
    parser.add_argument("--detector_bbox_filter", default="nms", choices=["raw", "nms", "nms_v2", "wbf"])
    parser.add_argument("--detector_valid_bbox_filter", action="store_true")
    parser.add_argument("--freeze_batch_norm", action="store_true")
    parser.add_argument("--group_norm", action="store_true")
    parser.add_argument("--evaluator_alt", action="store_true")
    parser.add_argument("--pretrained_backbone_checkpoint", default=None)
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--dataset_dir", default="dataset-jpg")
    parser.add_argument("--dataset_nih_dir", default="dataset-nih")
    parser.add_argument("--default_root_dir", default=os.getcwd())
    parser.add_argument("--lr_finder", action="store_true")
    parser.add_argument("--neptune_logger", action="store_true")
    parser.add_argument("--neptune_project", default=None)
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--gpus", default=None, type=int)
    parser.add_argument("--precision", default=32, type=int)
    parser.add_argument("--accumulate_grad_batches", default=1, type=int)
    parser.add_argument("--model_name")
    parser.add_argument("--clf_image_size", default=456, type=int)
    parser.add_argument("--detector_image_size", default=512, type=int, choices=[x * 128 for x in range(4, 13)])
    parser.add_argument("--downconv", action="store_true")
    parser.add_argument("--batch_size", default=4, type=int)
    parser.add_argument("--num_workers", default=2, type=int)
    parser.add_argument("--fold_splits", default=10, type=int)
    parser.add_argument("--fold_index", default=0, type=int)
    parser.add_argument("--max_epochs", default=10, type=int)
    parser.add_argument("--anchor_scale", default=4, type=int)
    parser.add_argument("--aspect_ratios_expand", action="store_true")
    parser.add_argument("--max_det_per_image", default=100, type=int)
    parser.add_argument("--init_lr", default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=1e-5, type=float)
    parser.add_argument("--progress_bar_refresh_rate", default=1, type=int)

    args = parser.parse_args()

    if args.mode is None:
        raise ValueError("--mode should be one of ['classification', 'detection', 'detection_all']")

    # ----------
    # for debug
    # ----------
    if args.debug:
        args.max_epochs = 1
        args.limit_train_batches = 3
        args.limit_val_batches = 3

    # ----------
    # data (Senin tüm if/elif yapın burada duruyor)
    # ----------
    if args.mode == "classification":
        if args.clf_dataset == "concat":
            dm = XrayFindingConcatDataModule(
                dataset_dir=args.dataset_dir, dataset_nih_dir=args.dataset_nih_dir,
                batch_size=args.batch_size, num_workers=args.num_workers,
                fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=args.clf_image_size,
            )
        else:
            dm = XrayFindingDataModule(
                dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers,
                fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=args.clf_image_size,
            )
    elif args.mode == "detection":
        det_image_size = args.detector_image_size
        if args.downconv:
            det_image_size *= 2
        if args.detector_bbox_filter == "nms":
            dm = XrayDetectionNmsDataModule(dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers, fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=det_image_size, valid_filter=args.detector_valid_bbox_filter)
        elif args.detector_bbox_filter == "nms_v2":
            dm = XrayDetectionNmsDataModule_V2(dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers, fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=det_image_size, valid_filter=args.detector_valid_bbox_filter)
        elif args.detector_bbox_filter == "wbf":
            dm = XrayDetectionWbfDataModule(dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers, fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=det_image_size, valid_filter=args.detector_valid_bbox_filter)
        else:
            dm = XrayDetectionDataModule(dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers, fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=det_image_size)
    elif args.mode == "detection_all":
        det_image_size = args.detector_image_size
        if args.downconv:
            det_image_size *= 2
        if args.detector_bbox_filter == "nms":
            dm = XrayDetectionAllNmsDataModule(dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers, fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=det_image_size, valid_filter=args.detector_valid_bbox_filter)
        elif args.detector_bbox_filter == "nms_v2":
            dm = XrayDetectionAllNmsDataModule_V2(dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers, fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=det_image_size, valid_filter=args.detector_valid_bbox_filter)
        elif args.detector_bbox_filter == "wbf":
            dm = XrayDetectionAllWbfDataModule(dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers, fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=det_image_size, valid_filter=args.detector_valid_bbox_filter)
        else:
            dm = XrayDetectionAllDataModule(dataset_dir=args.dataset_dir, batch_size=args.batch_size, num_workers=args.num_workers, fold_splits=args.fold_splits, fold_index=args.fold_index, image_size=det_image_size)

    # ----------
    # model (Senin mantığın)
    # ----------
    if args.mode == "classification":
        dm.setup()
        model = XrayClassifier(model_name=args.model_name, init_lr=args.init_lr, weight_decay=args.weight_decay, max_epochs=args.max_epochs, group_norm=args.group_norm)
        checkpoint_callback = ModelCheckpoint(monitor="val_loss", filename="xray-classifier-{epoch:03d}-{val_loss:.4f}", save_last=True, save_top_k=3, mode="min")
    elif args.mode == "detection" or args.mode == "detection_all":
        dm.setup()
        include_nofinding = False if args.mode == "detection" else True
        evaluator = XrayEvaluator(dataset=dm.valid_dataset, include_nofinding=include_nofinding, downconv=args.downconv)
        evaluator_alt = ZFTurboEvaluator(image_size=args.detector_image_size, include_nofinding=include_nofinding) if args.evaluator_alt else None
        num_classes = 14 if args.mode == "detection" else 15
        model = XrayDetector(model_name=args.model_name, init_lr=args.init_lr, weight_decay=args.weight_decay, max_epochs=args.max_epochs, num_classes=num_classes, anchor_scale=args.anchor_scale, aspect_ratios_expand=args.aspect_ratios_expand, evaluator=evaluator, evaluator_alt=evaluator_alt, image_size=args.detector_image_size, freeze_batch_norm=args.freeze_batch_norm, group_norm=args.group_norm, pretrained_backbone_checkpoint=args.pretrained_backbone_checkpoint, max_det_per_image=args.max_det_per_image, downconv=args.downconv)
        checkpoint_callback = ModelCheckpoint(monitor="val_loss", filename="xray-detector-{epoch:03d}-{val_loss:.4f}", save_last=True, save_top_k=3, mode="min")

    # ----------
    # logger & trainer (MODERNİZE EDİLEN KRİTİK KISIM)
    # ----------
    if args.neptune_logger:
        logger = NeptuneLogger(api_key=os.environ["NEPTUNE_API_TOKEN"], project_name=args.neptune_project, experiment_name=args.experiment_name, params=args.__dict__, tags=["pytorch-lightning"])
    else:
        logger = True

    lr_monitor = LearningRateMonitor(logging_interval="step")

    # Trainer v2 uyumu için from_argparse_args yerine doğrudan Trainer nesnesi
    trainer = pl.Trainer(
        default_root_dir=args.default_root_dir,
        max_epochs=args.max_epochs,
        accelerator="gpu" if args.gpus else "cpu",
        devices=args.gpus if args.gpus else "auto",
        precision=args.precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[checkpoint_callback, lr_monitor],
        logger=logger,
        limit_train_batches=3 if args.debug else 1.0, # debug için ekleme
        limit_val_batches=3 if args.debug else 1.0     # debug için ekleme
    )

    if args.lr_finder:
        from pytorch_lightning.tuner import Tuner
        tuner = Tuner(trainer)
        lr_finder = tuner.lr_find(model=model, datamodule=dm)
        fig = lr_finder.plot(suggest=True)
        fig.savefig("./suggested_lr.png")
        print(lr_finder.suggestion())
    else:
        trainer.fit(model, dm)

if __name__ == "__main__":
    main()