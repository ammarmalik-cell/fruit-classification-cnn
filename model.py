import torch
import torch.nn as nn
from torchvision import models
from torchvision.models.resnet import ResNet34_Weights

def get_model(num_classes=5):
    # Load a pre-trained ResNet34 model
    weights = ResNet34_Weights.DEFAULT
    model = models.resnet34(weights=weights)
    
    # Freeze earlier layers to speed up training and prevent overfitting on small dataset
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace the final fully connected layer to match our number of classes
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    
    return model

if __name__ == '__main__':
    model = get_model()
    print(model)
