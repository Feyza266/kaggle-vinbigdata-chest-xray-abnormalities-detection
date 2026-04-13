import operator
import functools  # rgetattr için gerekli
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import pytorch_lightning as pl
import torchmetrics  # Yeni sürümlerde metrikler buradan gelir

import timm
from effdet import create_model, create_model_from_config
from effdet.config import get_efficientdet_config
from effdet.bench import _post_process, _batch_detection

from evaluator import XrayEvaluator, ZFTurboEvaluator

# --- Yardımcı Fonksiyonlar (Aynen Korundu) ---
def set_bn_eval(m):
    classname = m.__class__.__name__
    if "BatchNorm2d" in classname:
        m.affine = False
        m.weight.requires_grad = False
        m.bias.requires_grad = False
        m.eval()

def freeze_bn(model):
    model.apply(set_bn_eval)

def rsetattr(obj, attr, val):
    pre, _, post = attr.rpartition(".")
    return setattr(operator.attrgetter(pre)(obj) if pre else obj, post, val)

def set_gn(model):
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            bn = operator.attrgetter(name)(model)
            gn = torch.nn.GroupNorm(bn.num_features // 8, bn.num_features)
            rsetattr(model, name, gn)

class Compressor(nn.Module):
    def __init__(self, in_channels=3, conv_channels=8, downscale_factor=2):
        assert downscale_factor in [2, 3], "Only support 2x or 3x compression."
        super().__init__()
        self.avgpool = nn.AvgPool2d(downscale_factor)
        self.downconv = nn.Sequential(
            nn.Conv2d(in_channels, conv_channels, kernel_size=5, stride=downscale_factor, padding=2, bias=False),
            nn.BatchNorm2d(conv_channels),
            nn.ReLU(),
        )
        self.conv = nn.Conv2d(in_channels + conv_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x):
        x = torch.cat((self.avgpool(x), self.downconv(x)), dim=1)
        x = self.conv(x)
        return x

# --- Sınıflandırma Modeli ---
class XrayClassifier(pl.LightningModule):
    def __init__(self, model_name="tf_efficientnet_b0", pretrained=True, init_lr=1e-4, weight_decay=1e-5, max_epochs=10, group_norm=False):
        super().__init__()
        self.save_hyperparameters()
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=1)
        if group_norm:
            set_gn(self.model)

        # Metrikler modernize edildi
        self.train_acc = torchmetrics.Accuracy(task="binary")
        self.valid_acc = torchmetrics.Accuracy(task="binary")
        self.valid_precision = torchmetrics.Precision(task="binary")
        self.valid_recall = torchmetrics.Recall(task="binary")
        self.valid_auc = torchmetrics.AUROC(task="binary")

    def forward(self, x):
        return torch.sigmoid(self.model(x))

    def training_step(self, batch, batch_idx):
        image, target = batch
        output = self.model(image).squeeze()
        loss = F.binary_cross_entropy_with_logits(output, target.float())
        
        self.train_acc(torch.sigmoid(output), target)
        self.log("train_loss", loss, on_step=True, on_epoch=True)
        self.log("train_acc", self.train_acc, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        image, target = batch
        output = self.model(image).squeeze()
        loss = F.binary_cross_entropy_with_logits(output, target.float())
        pred = torch.sigmoid(output)

        self.valid_acc(pred, target)
        self.valid_precision(pred, target)
        self.valid_recall(pred, target)
        self.valid_auc(pred, target)

        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.valid_acc, on_epoch=True)
        return {"pred": pred, "target": target}

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.init_lr, weight_decay=self.hparams.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.hparams.max_epochs)
        return [optimizer], [scheduler]

# --- Nesne Tespiti Modeli ---
class XrayDetector(pl.LightningModule):
    def __init__(self, model_name="tf_efficientdet_d0", image_size=512, init_lr=1e-4, weight_decay=1e-5, max_epochs=10, num_classes=14, anchor_scale=4, aspect_ratios_expand=False, freeze_batch_norm=False, group_norm=False, pretrained=True, pretrained_backbone=True, pretrained_backbone_checkpoint=None, evaluator=None, evaluator_alt=None, max_det_per_image=100, downconv=False):
        super().__init__()
        self.save_hyperparameters(ignore=['evaluator', 'evaluator_alt'])
        self.evaluator = evaluator
        self.evaluator_alt = evaluator_alt
        self.compressor = Compressor() if downconv else None
        
        # Model Oluşturma
        config = get_efficientdet_config(model_name)
        config.image_size = (image_size, image_size)
        config.anchor_scale = anchor_scale
        config.max_det_per_image = max_det_per_image
        if aspect_ratios_expand:
            config.aspect_ratios = [(1.0, 1.0), (1.4, 0.7), (0.7, 1.4), (1.8, 0.6), (0.6, 1.8)]
            pretrained = False

        self.model = create_model_from_config(config, bench_task="train", num_classes=num_classes, pretrained=pretrained, pretrained_backbone=pretrained_backbone)

        if freeze_batch_norm: freeze_bn(self.model)
        if group_norm: set_gn(self.model)

        if pretrained_backbone_checkpoint:
            clf = XrayClassifier.load_from_checkpoint(pretrained_backbone_checkpoint)
            self.model.model.backbone.load_state_dict(clf.model.state_dict(), strict=False)

    def forward(self, x):
        if self.compressor: x = self.compressor(x)
        class_out, box_out = self.model.model(x)
        class_out, box_out, indices, classes = _post_process(class_out, box_out, num_levels=self.model.num_levels, num_classes=self.model.num_classes, max_detection_points=self.model.max_detection_points)
        return _batch_detection(x.shape[0], class_out, box_out, self.model.anchors.boxes, indices, classes, max_det_per_image=self.model.max_det_per_image, soft_nms=self.model.soft_nms)

    def training_step(self, batch, batch_idx):
        image, boxes, labels = batch["image"], batch["bboxes"], batch["labels"]
        if self.compressor:
            image = self.compressor(image)
            boxes = [x / 2 for x in boxes]
        
        output = self.model(image, {"bbox": boxes, "cls": labels})
        self.log("train_loss", output["loss"], on_step=True, on_epoch=True, prog_bar=True)
        return output["loss"]

    def validation_step(self, batch, batch_idx):
        image, boxes, labels = batch["image"], batch["bboxes"], batch["labels"]
        if self.compressor:
            image = self.compressor(image)
            boxes = [x / 2 for x in boxes]
        
        output = self.model(image, {"bbox": boxes, "cls": labels})
        detections = output["detections"]

        # Evaluator mantığı (Aynen korundu)
        if self.evaluator or self.evaluator_alt:
            img_idx = torch.arange(len(image), device=self.device) + (batch_idx * len(image))
            targets = {"img_idx": img_idx, "bbox": boxes, "cls": labels}
            if self.evaluator: self.evaluator.add_predictions(detections, targets)
            if self.evaluator_alt: self.evaluator_alt.add_predictions(detections, targets)

        self.log("val_loss", output["loss"], prog_bar=True)
        return output["loss"]

    def on_validation_epoch_end(self): # Modern Lightning ismi
        if self.evaluator:
            for k, v in self.evaluator.evaluate().items(): self.log(k, v)
        if self.evaluator_alt:
            for k, v in self.evaluator_alt.evaluate().items(): self.log(k, v)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.init_lr, weight_decay=self.hparams.weight_decay)
        return [optimizer], [CosineAnnealingLR(optimizer, T_max=self.hparams.max_epochs)]