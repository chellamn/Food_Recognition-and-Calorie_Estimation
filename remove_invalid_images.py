import os
from PIL import Image

# 👇 Path to your dataset folder (change only if needed)
base_dir = "C:/Users/chell/Downloads/ML_FoodProject"

bad_files = []
print("🔍 Checking for invalid or unreadable image files...\n")

for root, dirs, files in os.walk(base_dir):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")):
            path = os.path.join(root, file)
            try:
                with Image.open(path) as img:
                    img.verify()  # verify the image integrity
            except Exception:
                bad_files.append(path)
        else:
            # Ignore non-image files
            continue

print(f"\n❌ Found {len(bad_files)} invalid image(s):")
for f in bad_files[:50]:
    print("  -", f)

# Optional: Automatically delete bad files
delete = input("\n🗑️  Do you want to delete these files? (y/n): ").strip().lower()
if delete == 'y':
    for f in bad_files:
        try:
            os.remove(f)
        except:
            pass
    print(f"✅ Deleted {len(bad_files)} bad files.")
else:
    print("⚠️  No files deleted.")
