# Object Detection with Faster R-CNN

PyTorch tabanlı nesne tanıma projesi. Faster R-CNN (ResNet + FPN backbone) kullanarak **trafik işareti** ve **baret (hardhat)** tespiti yapar. FastAPI ile REST API, Grad-CAM ile açıklanabilir AI (XAI) desteği sunar.

## Özellikler

- Faster R-CNN + ResNet FPN backbone ile nesne tespiti
- YOLO formatında veri seti desteği
- TF32 / cuDNN optimizasyonları (RTX GPU)
- TensorBoard ile eğitim takibi
- FastAPI tabanlı REST inference API
- Grad-CAM / EigenCAM ile ısı haritası görselleştirme
- Albumentations ile veri artırma (augmentation)
- Active learning desteği (`train_active.py`)

## Proje Yapısı

```
PythonProject1/
├── src/
│   ├── train.py            # Ana eğitim döngüsü
│   ├── train_v3.py         # Gelişmiş eğitim versiyonu
│   ├── train_active.py     # Active learning eğitimi
│   ├── dataset.py          # YOLO dataset loader
│   ├── dataset_v2.py       # Güncellenmiş dataset loader
│   ├── api.py              # FastAPI inference endpoint (baret)
│   ├── api_v2.py           # FastAPI inference endpoint (v2)
│   ├── inference.py        # Tekil görüntü inference
│   ├── evaluate_final.py   # Model değerlendirme
│   ├── frontend.py         # Gradio / frontend arayüzü
│   └── frontend_v2.py      # Güncellenmiş frontend
├── models/                 # Eğitilmiş model ağırlıkları (.pth)
├── dataset/                # Eğitim veri seti (YOLO formatı)
├── dataset_v2/             # Güncellenmiş veri seti
├── requirements.txt        # Python bağımlılıkları
└── main.py                 # CUDA kontrol scripti
```

## Kurulum

```bash
# Sanal ortam oluştur
python -m venv .venv
.venv\Scripts\activate

# Bağımlılıkları yükle
pip install -r requirements.txt
```

> GPU için CUDA uyumlu PyTorch sürümünü [pytorch.org](https://pytorch.org) üzerinden ayrıca kurmanız gerekebilir.

## Kullanım

### CUDA Kontrolü
```bash
python main.py
```

### Model Eğitimi
```bash
python -m src.train
```

### API Başlatma
```bash
uvicorn src.api:app --reload
```

API çalıştıktan sonra `http://localhost:8000/docs` adresinden Swagger UI'a erişebilirsiniz.

### Inference
```bash
python -m src.inference
```

## Veri Seti Formatı

Veri seti YOLO formatında olmalıdır:
```
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## Gereksinimler

- Python 3.11+
- PyTorch (CUDA destekli)
- torchvision
- fastapi, uvicorn
- albumentations
- pytorch-grad-cam
- opencv-python
- tqdm, tensorboard
