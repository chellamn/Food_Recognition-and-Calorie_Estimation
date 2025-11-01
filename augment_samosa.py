from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import os, glob

# Folder that contains your original samosa images
src_dir = "data/samosa"

# Define augmentation rules
datagen = ImageDataGenerator(
    rotation_range=15,
    brightness_range=[0.8, 1.2],
    zoom_range=0.1,
    horizontal_flip=True
)

# Loop through all JPEG images and augment
for img_path in glob.glob(f"{src_dir}/*.jpeg"):
    img = load_img(img_path)
    x = img_to_array(img)
    x = x.reshape((1,) + x.shape)
    i = 0
    for batch in datagen.flow(
        x,
        batch_size=1,
        save_to_dir=src_dir,   # Save new images here
        save_prefix="aug",     # Prefix for augmented images
        save_format="jpeg"
    ):
        i += 1
        if i > 10:  # Create 10 variations per image
            break

print("✅ Augmentation complete! Check your 'data/samosa' folder.")
