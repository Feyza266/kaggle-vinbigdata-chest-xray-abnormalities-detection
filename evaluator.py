import numpy as np
import torch
from typing import List, Dict, Any # Eksik importlar eklendi

from effdet.evaluator import Evaluator
import effdet.evaluation.detection_evaluator as tfm_eval
from map_boxes import mean_average_precision_for_boxes

class XrayEvaluator(Evaluator):
    def __init__(
        self,
        dataset,
        distributed=False,
        pred_yxyx=False,
        evaluator_cls=tfm_eval.PascalDetectionEvaluator,
        include_nofinding=False,
        downconv=False,
    ):
        super().__init__(distributed=distributed, pred_yxyx=pred_yxyx)
        self.include_nofinding = include_nofinding
        self._evaluator = evaluator_cls(
            categories=self.get_categories(), matching_iou_threshold=0.4
        )
        self._eval_metric_name = self._evaluator._metric_names[0]
        self._dataset = dataset
        self.downconv = downconv
        self.img_indices = []
        self.predictions = []

    def reset(self):
        self._evaluator.clear()
        self.img_indices = []
        self.predictions = []

    def evaluate(self):
        for img_idx, img_dets in zip(self.img_indices, self.predictions):
            sample = self._dataset.__getitem__(img_idx)

            if self.downconv:
                sample_bboxes = sample["bboxes"].numpy() / 2
            else:
                sample_bboxes = sample["bboxes"].numpy()

            sample_labels = sample["labels"].numpy()

            gt = {
                "bbox": sample_bboxes,
                "cls": sample_labels,
            }
            self._evaluator.add_single_ground_truth_image_info(img_idx, gt)

            # Bbox formatı düzenlemesi (Orijinal mantık korundu)
            bbox = img_dets[:, 0:4] if self.pred_yxyx else img_dets[:, [1, 0, 3, 2]]
            det = dict(bbox=bbox, score=img_dets[:, 4], cls=img_dets[:, 5])
            self._evaluator.add_single_detected_image_info(img_idx, det)

        metrics = self._evaluator.evaluate()
        self.reset()
        return metrics

    def get_categories(self):
        original_categories = [
            {"id": 0, "name": "Aortic enlargement"},
            {"id": 1, "name": "Atelectasis"},
            {"id": 2, "name": "Calcification"},
            {"id": 3, "name": "Cardiomegaly"},
            {"id": 4, "name": "Consolidation"},
            {"id": 5, "name": "ILD"},
            {"id": 6, "name": "Infiltration"},
            {"id": 7, "name": "Lung Opacity"},
            {"id": 8, "name": "Nodule/Mass"},
            {"id": 9, "name": "Other lesion"},
            {"id": 10, "name": "Pleural effusion"},
            {"id": 11, "name": "Pleural thickening"},
            {"id": 12, "name": "Pneumothorax"},
            {"id": 13, "name": "Pulmonary fibrosis"},
        ]

        if self.include_nofinding:
            original_categories.append({"id": 14, "name": "No finding"})

        # Class label 1-index dönüşümü (Aynen korundu)
        categories = [
            {"id": cat["id"] + 1, "name": cat["name"]} for cat in original_categories
        ]
        return categories


class ZFTurboEvaluator(object):
    def __init__(self, image_size, iou_thr=0.4, include_nofinding=False):
        self.image_size = image_size
        self.iou_thr = iou_thr
        self.include_nofinding = include_nofinding
        self.categories = self.get_categories()
        self.det_ids: List[Any] = []
        self.det_list: List[Any] = []
        self.ann_boxes: List[Any] = []
        self.ann_labels: List[Any] = []

    def add_predictions(self, detections, target):
        self.det_ids.append(target["img_idx"])
        self.det_list.append(detections)
        self.ann_boxes.append(target["bbox"])
        self.ann_labels.append(target["cls"])

    def reset(self):
        self.det_ids = []
        self.det_list = []
        self.ann_boxes = []
        self.ann_labels = []

    def evaluate(self):
        anns = []
        dets = []

        # Annotations (Ground Truth) işleme
        for batch_ids, batch_labels, batch_boxes in zip(
            self.det_ids, self.ann_labels, self.ann_boxes
        ):
            for i, (labels, boxes) in enumerate(zip(batch_labels, batch_boxes)):
                labels_np = labels.detach().cpu().numpy().reshape(-1, 1)
                boxes_np = boxes.detach().cpu().numpy()
                
                # yxyx to xxyy ve normalize (Aynen korundu)
                boxes_np = boxes_np[:, [1, 3, 0, 2]] / self.image_size
                
                row = np.column_stack((labels_np, boxes_np))
                for item in row:
                    # NumPy 2.0 uyumlu object array oluşturma
                    img_id = str(batch_ids[i].item() if torch.is_tensor(batch_ids[i]) else batch_ids[i])
                    ann = np.array([img_id, *item], dtype=object)
                    anns.append(ann.reshape(1, -1))

        if len(anns) > 0:
            anns = np.concatenate(anns, axis=0)
        else:
            return {"ZFTurbo_mAP@0.4IOU": 0.0}

        # Detections (Predictions) işleme
        for batch_ids, batch_detections in zip(self.det_ids, self.det_list):
            for i, detections in enumerate(batch_detections):
                detections_np = detections.detach().cpu().numpy()
                for item in detections_np:
                    # xyxy to xxyy formatı ve normalize (Orijinal indisler korundu)
                    # [5: class, 4: score, 0: xmin, 2: xmax, 1: ymin, 3: ymax]
                    processed_item = item[[5, 4, 0, 2, 1, 3]]
                    processed_item[2:] /= self.image_size
                    
                    img_id = str(batch_ids[i].item() if torch.is_tensor(batch_ids[i]) else batch_ids[i])
                    det = np.array([img_id, *processed_item], dtype=object)
                    dets.append(det.reshape(1, -1))

        if len(dets) > 0:
            dets = np.concatenate(dets, axis=0)
        else:
            return {"ZFTurbo_mAP@0.4IOU": 0.0}

        # mAP hesaplama
        mean_ap, average_precisions = mean_average_precision_for_boxes(
            anns, dets, iou_threshold=self.iou_thr, verbose=False
        )

        category_index = {float(cat["id"]): cat for cat in self.categories}
        metrics = {"ZFTurbo_mAP@0.4IOU": mean_ap}
        metrics_prefix = f"ZFTurbo_ByCategory/AP@{self.iou_thr}IOU/"

        for key, value in average_precisions.items():
            cat_name = category_index[float(key)]["name"]
            metrics[metrics_prefix + cat_name] = value[0]

        self.reset()
        return metrics

    def get_categories(self):
        original_categories = [
            {"id": 0, "name": "Aortic enlargement"},
            {"id": 1, "name": "Atelectasis"},
            {"id": 2, "name": "Calcification"},
            {"id": 3, "name": "Cardiomegaly"},
            {"id": 4, "name": "Consolidation"},
            {"id": 5, "name": "ILD"},
            {"id": 6, "name": "Infiltration"},
            {"id": 7, "name": "Lung Opacity"},
            {"id": 8, "name": "Nodule/Mass"},
            {"id": 9, "name": "Other lesion"},
            {"id": 10, "name": "Pleural effusion"},
            {"id": 11, "name": "Pleural thickening"},
            {"id": 12, "name": "Pneumothorax"},
            {"id": 13, "name": "Pulmonary fibrosis"},
        ]
        if self.include_nofinding:
            original_categories.append({"id": 14, "name": "No finding"})

        return [{"id": cat["id"] + 1, "name": cat["name"]} for cat in original_categories]