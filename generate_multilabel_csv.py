import os
import csv

# === Paths ===
csv_path = "multilabel_labels.csv"
base_dirs = [
    r"C:/Users/chell/Downloads/ML_FoodProject/data",  # single-label folders
    r"C:/Users/chell/Downloads/ML_FoodProject/images/multilabel_data"  # multi-label folders
]

# === Known label mappings ===
folder_labels = {
    "idli": "idli",
    "dosa": "dosa",
    "sambar": "sambar",
    "samosa": "samosa",
    "tomato_chutney": "tomato_chutney",
    "coconut_chutney": "coconut_chutney",
    "idli_sambar": "idli,sambar",
    "dosa_sambar": "dosa,sambar",
    "idli_dosa": "idli,dosa"
}

# === Generate CSV ===
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "labels"])  # header

    for base_dir in base_dirs:
        for folder_name, label in folder_labels.items():
            folder_path = os.path.join(base_dir, folder_name)
            if not os.path.exists(folder_path):
                print(f"⚠️ Skipping missing folder: {folder_path}")
                continue

            for img_name in os.listdir(folder_path):
                if img_name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    abs_path = os.path.join(folder_path, img_name)
                    writer.writerow([abs_path.replace("\\", "/"), label])

print(f"\n✅ multilabel_labels.csv successfully generated with all folders merged!")
print(f"📄 File saved at: {os.path.abspath(csv_path)}")
