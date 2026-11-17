import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageStat, ImageOps
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "resnet18_finetuned_layer4.pth"
CLASS_PATH = BASE_DIR / "model" / "classes.json"

with open(CLASS_PATH, "r") as f:
    classes = json.load(f)

# build the empty shell, then load the trained weights
model = models.resnet18(weights=None)
model.fc = nn.Linear(in_features=model.fc.in_features, out_features=len(classes))
state_dict = torch.load(MODEL_PATH, map_location=torch.device("cpu"), weights_only=True)
print(model.load_state_dict(state_dict))
model.eval()

# built once, reused for every image
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def crop_and_pad(img):
    bbox = img.getbbox()
    if bbox is None:
        return img
    cropped = img.crop(bbox)
    side = max(cropped.size)
    width,height = cropped.size
    padded = Image.new("L", (side, side), 0)
    padded.paste(cropped, ((side - width) // 2, (side - height) // 2))
    border = round(side * 2 / 28)
    framed = ImageOps.expand(padded, border=border, fill=0)
    return framed

def predict_image(img):
        # model was trained on white-on-black; flip black-on-white images
    brightness = ImageStat.Stat(img).mean[0]
    if brightness > 127:
        img = ImageOps.invert(img)
    bbox=img.getbbox()
    if bbox is None:
            raise ValueError("Image is empty")
    img = crop_and_pad(img)
    input_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)
        top_probs, top_indices = torch.topk(probabilities, 3)

    return [
        (classes[idx], prob)
        for prob, idx in zip(top_probs[0].tolist(), top_indices[0].tolist())
    ]
def predict_top3(path):
    img = Image.open(path).convert("L")
    return predict_image(img)

if __name__ == "__main__":
    sample_files = sorted((BASE_DIR / "samples").glob("*.png"))
    top1_hits = 0
    top3_hits = 0

    for p in sample_files:
        preds = predict_top3(p)
        true_label = p.name.split("__")[0]
        names = [name for name, _ in preds]

        top1_ok = names[0] == true_label
        top3_ok = true_label in names
        top1_hits += top1_ok
        top3_hits += top3_ok

        print(f"{p.name}  (true: {true_label})")
        for name, prob in preds:
            print(f"    {name}: {prob * 100:.2f}%")
        print(f"    top-1: {top1_ok}  top-3: {top3_ok}")

    print(f"top-1: {top1_hits}/{len(sample_files)}")
    print(f"top-3: {top3_hits}/{len(sample_files)}")