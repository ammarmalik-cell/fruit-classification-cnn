import streamlit as st
import torch
from torchvision import models, transforms
from PIL import Image

from model import get_model

@st.cache_resource(show_spinner="Loading new ResNet34 brain...")
def load_model():
    device = torch.device('cpu')
    with open('classes.txt', 'r') as f:
        num_classes = len([line.strip() for line in f.readlines() if line.strip()])
    model = get_model(num_classes)
    model.load_state_dict(torch.load('best_model.pth', map_location=device, weights_only=True))
    model.eval()
    return model

with open('classes.txt', 'r') as f:
    classes = [line.strip() for line in f.readlines()]

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

st.title('Fruit Classification CNN')
st.write('Upload an image of an Apple, Banana, Orange, Grape, or Mango.')

uploaded_file = st.file_uploader('Choose an image...', type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    st.write('Classifying...')
    img_t = transform(image)
    batch_t = torch.unsqueeze(img_t, 0)
    
    with torch.no_grad():
        out = model(batch_t)
    
    probabilities = torch.nn.functional.softmax(out[0], dim=0)
    top_prob, top_catid = torch.max(probabilities, 0)
    
    st.subheader(f'Prediction: {classes[top_catid.item()]}')
    st.write(f'Confidence: {top_prob.item()*100:.2f}%')
