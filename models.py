import torch
import torch.nn as nn
from torchvision.models import vgg16_bn, VGG16_BN_Weights
from torchvision.models import densenet121, DenseNet121_Weights

def get_vgg_model(num_classes, pretrained=True, freeze_features=True):
    """
    Returns a VGG16 model with Batch Normalization.
    If pretrained is True, loads weights trained on ImageNet.
    If freeze_features is True, freezes the convolutional feature extractor parameters.
    """
    if pretrained:
        weights = VGG16_BN_Weights.DEFAULT
        model = vgg16_bn(weights=weights)
    else:
        model = vgg16_bn(weights=None)
        
    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False
            
    # Replace the last linear layer in the classifier
    # VGG16 classifier structure:
    # (0): Linear(in_features=25088, out_features=4096, bias=True)
    # (1): ReLU(inplace=True)
    # (2): Dropout(p=0.5, inplace=False)
    # (3): Linear(in_features=4096, out_features=4096, bias=True)
    # (4): ReLU(inplace=True)
    # (5): Dropout(p=0.5, inplace=False)
    # (6): Linear(in_features=4096, out_features=1000, bias=True)
    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, num_classes)
    
    return model

def get_densenet_model(num_classes, pretrained=True, freeze_features=True):
    """
    Returns a DenseNet121 model.
    If pretrained is True, loads weights trained on ImageNet.
    If freeze_features is True, freezes the feature extractor parameters.
    """
    if pretrained:
        weights = DenseNet121_Weights.DEFAULT
        model = densenet121(weights=weights)
    else:
        model = densenet121(weights=None)
        
    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False
            
    # Replace the last linear layer (classifier)
    # DenseNet classifier is simply a single Linear layer: Linear(in_features=1024, out_features=1000)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    
    return model
