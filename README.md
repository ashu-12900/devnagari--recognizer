# Devanagari Handwritten Character Recognizer

Upload an image of a handwritten Devanagari character or digit and get the model’s prediction. Built with PyTorch (fine-tuned ResNet18), FastAPI and Streamlit.

**Live demo:** https://devnagari-recognizer-1.onrender.com/

![Demo](demo.gif)

## Results

| Model | Accuracy |
|---|---|
| ResNet18, frozen feature extractor (v1) | 77.68% (test) |
| ResNet18, frozen, with mild RandomAffine (v2) | ~60–63% (validation) |
| **ResNet18, fine-tuned `layer4`** | **98.91% (test)**, 98.98% (validation) |

The fine-tuned model reached a test loss of 0.0361.

## Approach

- Started with a custom CNN, then added batch normalization.
- Tried ResNet18 as a frozen feature extractor, which underperformed.
- Unfroze `layer4` with a lower learning rate (1e-4) than the new classifier head (1e-3), and trained for 20 epochs with a cosine schedule.

The model classifies 46 classes.

## Architecture

```
Streamlit frontend  →  FastAPI backend  →  ResNet18 (CPU)
```

- **Backend:** validates input with Pydantic and error handling. Blank images and non-image files such as PDFs return HTTP 400.
- **Frontend:** image upload, prediction with confidence percentages, and clear error messages if the backend rejects a file or is unreachable.

## Project structure

```
backend/     FastAPI app
frontend/    Streamlit app (app.py, requirements.txt)
model/       resnet18_finetuned_layer4.pth, classes.json
Dockerfile   Backend image
```

## Run locally

Tested on Linux (WSL2 Ubuntu).

```bash
git clone https://github.com/ashu-12900/devnagari--recognizer.git
cd devnagari--recognizer
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -r frontend/requirements.txt
```

Start the backend:

```bash
cd backend
python -m uvicorn main:app --reload
```

In a second terminal, from the project root with the venv activated:

```bash
python -m streamlit run frontend/app.py
```

## Input format

The model was trained on **white characters on a black background**. Images in the opposite style (dark ink on white paper) may be predicted poorly.

## Future work

- Confusion matrix and per-class classification report
- Practice mode to help children learn Hindi characters and digits

## Author

**Anshuman Bhatt** · [GitHub](https://github.com/ashu-12900) · [LinkedIn](https://linkedin.com/in/anshuman-bhatt-ml)