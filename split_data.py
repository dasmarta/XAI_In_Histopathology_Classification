import os
import shutil
import random

source_folder = 'dataset/images'
train_folder = 'dataset/train'
val_folder = 'dataset/val'
test_folder = 'dataset/test'

classes = os.listdir(source_folder)

for class_name in classes:
    class_folder = os.path.join(source_folder, class_name)

    if os.path.isdir(class_folder):
        os.makedirs(os.path.join(train_folder, class_name), exist_ok=True)
        os.makedirs(os.path.join(val_folder, class_name), exist_ok=True)
        os.makedirs(os.path.join(test_folder, class_name), exist_ok=True)
        all_images = os.listdir(class_folder)
        
        random.shuffle(all_images)

        train_size = int(0.7 * len(all_images))
        val_size = int(0.15 * len(all_images))
        test_size = len(all_images) - train_size - val_size

        train_images = all_images[:train_size]
        val_images = all_images[train_size:train_size + val_size]
        test_images = all_images[train_size + val_size:]

        for image in train_images:
            shutil.move(os.path.join(class_folder, image), os.path.join(train_folder, class_name, image))

        for image in val_images:
            shutil.move(os.path.join(class_folder, image), os.path.join(val_folder, class_name, image))

        for image in test_images:
            shutil.move(os.path.join(class_folder, image), os.path.join(test_folder, class_name, image))