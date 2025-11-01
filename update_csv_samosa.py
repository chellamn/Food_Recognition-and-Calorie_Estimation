import os, csv

# Folder where augmented samosa images are stored
folder = "data/samosa"

# Path to your main CSV file
csv_file = "multilabel_labels.csv"

# Append new image entries
with open(csv_file, "a", newline="") as f:
    writer = csv.writer(f)
    for img in os.listdir(folder):
        if img.startswith("aug") and img.endswith(".jpeg"):
            writer.writerow([os.path.join(folder, img).replace("\\", "/"), "samosa"])

print("✅ Augmented image paths added to multilabel_labels.csv successfully!")
