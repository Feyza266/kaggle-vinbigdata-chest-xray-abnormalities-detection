import os
from argparse import ArgumentParser
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from tqdm import tqdm

# Senin kendi sınıfların
from datamodule import XrayTestDataModule
from models import XrayClassifier, XrayDetector

def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset_dir", default="dataset-jpg")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--mode", choices=["classification", "detection"], default="classification")
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--image_size", default=512, type=int)
    parser.add_argument("--num_workers", default=2, type=int)
    args = parser.parse_args()

    # 1. DataModule Hazırlığı
    dm = XrayTestDataModule(
        dataset_dir=args.dataset_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size
    )
    dm.setup()
    test_loader = dm.test_dataloader()

    # 2. Modeli Checkpoint'ten Yükleme (Modern Lightning Yöntemi)
    if args.mode == "classification":
        model = XrayClassifier.load_from_checkpoint(args.checkpoint_path)
    else:
        model = XrayDetector.load_from_checkpoint(args.checkpoint_path)

    model.eval()
    model.freeze() # Gradyan hesaplamayı kapatır, hızı artırır

    # GPU Kontrolü
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    results = []
    print(f"Starting prediction in {args.mode} mode...")

    # 3. Tahmin Döngüsü
    with torch.no_grad():
        for batch in tqdm(test_loader):
            # TestDataModule image, image_id, height, width döndürür
            images, image_ids, heights, widths = batch
            images = images.to(device)
            
            outputs = model(images)
            
            # Sonuçları işle (Classification örneği)
            if args.mode == "classification":
                preds = outputs.cpu().numpy()
                for iid, p in zip(image_ids, preds):
                    results.append({"image_id": iid, "prediction": p[0]})
            
            # Detection modunda buraya NMS/WBF sonrası sonuç işleme eklenebilir

    # 4. Kaydetme
    df_results = pd.DataFrame(results)
    df_results.to_csv("submission.csv", index=False)
    print("Predictions saved to submission.csv")

if __name__ == "__main__":
    main()