from fastapi import FastAPI, File, UploadFile
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np
import cv2

app = FastAPI()

class ObjectDetector(nn.Module):
    def __init__(self, baseModel, numClasses):
        super(ObjectDetector, self).__init__()
        self.baseModel = baseModel
        self.numClasses = numClasses
        in_f = baseModel.fc.in_features
        self.regressor = nn.Sequential(
            nn.Linear(in_f, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 4),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Linear(in_f, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, self.numClasses)
        )
        self.baseModel.fc = nn.Identity()

    def forward(self, x):
        features = self.baseModel(x)
        return self.regressor(features), self.classifier(features)

CLASSES = ['mask_weared_incorrect', 'with_mask', 'without_mask']
DEVICE = 'cpu'

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

resnet = models.resnet50(weights=None)
for param in resnet.parameters():
    param.requires_grad = False
model = ObjectDetector(resnet, numClasses=3)
model.load_state_dict(torch.load('detector_weights.pth', map_location=DEVICE))
model.eval()

@app.get("/")
def root():
    return {"message": "Face Mask Detector API"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    image_t = torch.tensor(image.transpose((2, 0, 1)), dtype=torch.float32)
    image_t = transform(image_t).unsqueeze(0)
    with torch.no_grad():
        _, classPreds = model(image_t)
    probs = torch.nn.Softmax(dim=-1)(classPreds)
    confidence = probs.max().item()
    label = CLASSES[probs.argmax(dim=-1).item()]
    return {"label": label, "confidence": round(confidence, 4)}
