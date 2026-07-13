import os
import json
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, render_template
from PIL import Image
from torchvision import transforms
from models import get_vgg_model, get_densenet_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables to store model and classification categories
model = None
model_name = None
categories = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet standard normalization parameters
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

# Transform pipeline for inference
infer_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

def load_best_model():
    global model, model_name, categories
    
    checkpoints_dir = "checkpoints"
    stats_path = os.path.join(checkpoints_dir, "comparison_stats.json")
    
    # 1. Determine which model is best based on comparison stats
    best_model_type = "densenet" # default fallback
    if os.path.exists(stats_path):
        try:
            with open(stats_path, "r") as f:
                stats = json.load(f)
                vgg_acc = stats.get("vgg", {}).get("test_acc", 0)
                dense_acc = stats.get("densenet", {}).get("test_acc", 0)
                if vgg_acc > dense_acc:
                    best_model_type = "vgg"
                else:
                    best_model_type = "densenet"
                print(f"Stats loaded. Best model: {best_model_type} (VGG: {vgg_acc:.4f}, DenseNet: {dense_acc:.4f})")
        except Exception as e:
            print(f"Error reading comparison stats, defaulting to densenet: {e}")
            
    checkpoint_path = os.path.join(checkpoints_dir, f"best_{best_model_type}.pth")
    
    # Fallback to whatever checkpoint is available if the decided one doesn't exist
    if not os.path.exists(checkpoint_path):
        vgg_path = os.path.join(checkpoints_dir, "best_vgg.pth")
        dense_path = os.path.join(checkpoints_dir, "best_densenet.pth")
        if os.path.exists(dense_path):
            checkpoint_path = dense_path
            best_model_type = "densenet"
        elif os.path.exists(vgg_path):
            checkpoint_path = vgg_path
            best_model_type = "vgg"
        else:
            print("No checkpoints found. Run compare.py first.")
            return False
            
    print(f"Loading checkpoint: {checkpoint_path}...")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        categories = checkpoint['categories']
        num_classes = len(categories)
        
        if best_model_type == "vgg":
            model = get_vgg_model(num_classes=num_classes, pretrained=False, freeze_features=False)
            model_name = "VGG-16 (BN)"
        else:
            model = get_densenet_model(num_classes=num_classes, pretrained=False, freeze_features=False)
            model_name = "DenseNet-121"
            
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        print(f"Successfully loaded {model_name} onto {device}!")
        return True
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False

@app.route('/')
def home():
    # Attempt to load model if not loaded yet
    if model is None:
        load_best_model()
    
    # Pass metadata to template
    return render_template('index.html', model_name=model_name, categories=categories)

@app.route('/predict', methods=['POST'])
def predict():
    global model, categories
    
    if model is None:
        success = load_best_model()
        if not success:
            return jsonify({'error': 'Model has not been trained or loaded. Please run comparison first.'}), 500
            
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    try:
        # Save uploaded file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        # Load and transform image
        image = Image.open(filepath).convert('RGB')
        tensor = infer_transform(image).unsqueeze(0).to(device)
        
        # Run inference
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            
        # Get predictions
        prob_list = probabilities.cpu().numpy().tolist()
        pred_idx = int(torch.argmax(probabilities).item())
        pred_class = categories[pred_idx]
        pred_prob = prob_list[pred_idx]
        
        # Build response with probabilities for all classes
        class_predictions = []
        for idx, cat in enumerate(categories):
            class_predictions.append({
                'category': cat,
                'probability': prob_list[idx]
            })
            
        # Sort predictions by probability descending
        class_predictions = sorted(class_predictions, key=lambda x: x['probability'], reverse=True)
        
        return jsonify({
            'success': True,
            'model_name': model_name,
            'prediction': pred_class,
            'confidence': pred_prob,
            'all_predictions': class_predictions,
            'image_url': f'/static/uploads/{file.filename}'
        })
        
    except Exception as e:
        return jsonify({'error': f'Inference failed: {str(e)}'}), 500

if __name__ == '__main__':
    # Run server
    app.run(host='0.0.0.0', port=5000, debug=True)
