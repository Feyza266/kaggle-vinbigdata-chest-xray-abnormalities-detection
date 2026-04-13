from argparse import ArgumentParser
import os
import warnings
import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
from tqdm import tqdm

warnings.filterwarnings(action="ignore", category=UserWarning)

def read_xray(path, voi_lut=True, fix_monochrome=True, downscale_factor=1):
    # DICOM okuma işlemi
    dicom = pydicom.dcmread(path) # read_file yerine dcmread daha günceldir

    if voi_lut:
        data = apply_voi_lut(dicom.pixel_array, dicom)
    else:
        data = dicom.pixel_array

    if fix_monochrome and dicom.PhotometricInterpretation == "MONOCHROME1":
        data = np.amax(data) - data

    # Normalizasyon
    data = data - np.min(data)
    data = data / np.max(data)
    data = (data * 255).astype(np.uint8)

    if downscale_factor != 1:
        new_shape = tuple([int(x / downscale_factor) for x in data.shape])
        data = cv2.resize(data, (new_shape[1], new_shape[0]))

    return data

def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="dataset")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    raw_data_dir = args.dataset_dir
    jpg_data_dir = "dataset-jpg"

    os.makedirs(jpg_data_dir, exist_ok=True)
    os.makedirs(os.path.join(jpg_data_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(jpg_data_dir, "test"), exist_ok=True)

    train_images = [f for f in os.listdir(os.path.join(raw_data_dir, "train")) if f.endswith('.dicom')]
    test_images = [f for f in os.listdir(os.path.join(raw_data_dir, "test")) if f.endswith('.dicom')]

    df = pd.read_csv(os.path.join(raw_data_dir, "train.csv"))
    IMAGE_SIZE = 1024

    print(f"Making train images - {IMAGE_SIZE} px jpg")
    pbar = tqdm(train_images[:10] if args.debug else train_images)

    # ÖNEMLİ: Boş liste kullanarak Pandas append hatasından kurtuluyoruz
    new_df_list = []

    for raw_image in pbar:
        image_path = os.path.join(raw_data_dir, "train", raw_image)
        try:
            img = read_xray(image_path, downscale_factor=1)
        except Exception as e:
            print(f"Error reading {raw_image}: {e}")
            continue

        scale_x = IMAGE_SIZE / img.shape[1]
        scale_y = IMAGE_SIZE / img.shape[0]
        image_id = raw_image.split(".")[0]

        temp_df = df[df.image_id == image_id].copy()
        
        # Orijinal boyutları sakla
        temp_df["raw_width"] = img.shape[1]
        temp_df["raw_height"] = img.shape[0]
        
        # Kutuları (Bboxes) 1024x1024 boyutuna göre yeniden ölçekle
        if not temp_df.empty:
            temp_df["x_min"] = (temp_df["x_min"] * scale_x).round(0)
            temp_df["x_max"] = (temp_df["x_max"] * scale_x).round(0)
            temp_df["y_min"] = (temp_df["y_min"] * scale_y).round(0)
            temp_df["y_max"] = (temp_df["y_max"] * scale_y).round(0)
            new_df_list.append(temp_df)

        # Görüntüyü yeniden boyutlandır ve kaydet
        img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(jpg_data_dir, "train", f"{image_id}.jpg"), img_resized)

    # Tüm listeyi tek seferde DataFrame'e çeviriyoruz (Hızlı ve Hatasız)
    if new_df_list:
        final_df = pd.concat(new_df_list, ignore_index=True)
        final_df.to_csv(os.path.join(jpg_data_dir, "train.csv"), index=False)

    print(f"Making test images - {IMAGE_SIZE} px jpg")
    pbar_test = tqdm(test_images[:10] if args.debug else test_images)

    for raw_image in pbar_test:
        image_id = raw_image.split(".")[0]
        try:
            img = read_xray(os.path.join(raw_data_dir, "test", raw_image), downscale_factor=1)
            img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(jpg_data_dir, "test", f"{image_id}.jpg"), img_resized)
        except Exception as e:
            print(f"Error reading test {raw_image}: {e}")

if __name__ == "__main__":
    main()