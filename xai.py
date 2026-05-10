import os
import cv2
import torch
import numpy as np
import torchvision.models as models
import torch.nn as nn
from pytorch_grad_cam import (GradCAM, ScoreCAM, LayerCAM, GradCAMPlusPlus,HiResCAM)
from pytorch_grad_cam.utils.image import (show_cam_on_image, preprocess_image)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_classes=5
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(in_features=512, out_features=num_classes)
model = model.to(device)
model.eval()
target_layers = [model.layer4]
model.load_state_dict(torch.load('models/resnet_model.pth'))

classes = ["basophil", "eosinophil", "monocyte", "neutrophil", "lymphocyte"]
methods = {"GradCAM": GradCAM, "ScoreCAM": ScoreCAM, "LayerCAM": LayerCAM, "GradCAMPlusPlus":GradCAMPlusPlus, "HiResCAM":HiResCAM}

output_dir="output_xai"
os.makedirs(output_dir, exist_ok=True)

for method in methods.keys():
     os.makedirs(os.path.join(output_dir, method), exist_ok=True)
     for cls in classes:
        os.makedirs(os.path.join(output_dir, method, cls), exist_ok=True)

val = "dataset/val"

for cls in classes:
    class_dir = os.path.join(val, cls)
    images = os.listdir(class_dir)[:15]

    for img in images:
        img_path = os.path.join(class_dir, img)
        rgb_img = cv2.imread(img_path, 1)[:, :, ::-1]
        rgb_img = np.float32(rgb_img) / 255
        input_tensor = preprocess_image(rgb_img,
                                        mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225]).to(device)    

        targets = None

        for method, cam_algorithm in methods.items():
            with cam_algorithm(model=model,target_layers=target_layers) as cam:   
                grayscale_cam = cam(input_tensor=input_tensor,targets=targets, aug_smooth=True, eigen_smooth=True)
                grayscale_cam = grayscale_cam[0, :]
                cam_image = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
                cam_image = cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)

            
            output_path = os.path.join(output_dir, method, cls, f"{img}_cam.jpg")
            cv2.imwrite(output_path, cam_image)