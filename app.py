import gradio as gr
import torch
from torchvision import transforms
from PIL import Image
from model import get_model
import os

# Load classes
if os.path.exists('classes.txt'):
    with open('classes.txt', 'r') as f:
        class_names = f.read().splitlines()
else:
    class_names = ['Apples', 'Bananas', 'Grapes', 'Mangoes', 'Oranges']

# Initialize model
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = get_model(num_classes=len(class_names))

# Load weights if available
if os.path.exists('best_model.pth'):
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
model = model.to(device)
model.eval()

# Transforms
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_image(img):
    if img is None:
        return None
        
    # Convert Gradio image (numpy array or PIL) to PIL Image if necessary
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img).convert('RGB')
        
    input_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        
    # Create dictionary of class probabilities
    confidences = {class_names[i]: float(probabilities[i]) for i in range(len(class_names))}
    return confidences

# Create Gradio interface
interface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=5),
    title="Fruit Classification",
    description="Upload an image of an Apple, Banana, Orange, Grape, or Mango."
)

if __name__ == "__main__":
    interface.launch(share=False)
