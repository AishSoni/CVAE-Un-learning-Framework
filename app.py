import streamlit as st
import torch
import torch.nn.functional as F
import os
import glob
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import numpy as np

from model import OneHotCVAE

st.set_page_config(page_title="VAE Model Viewer", layout="wide")

FASHION_CLASSES = {
    'T-shirt': 0,
    'Trouser': 1,
    'Pullover': 2,
    'Dress': 3,
    'Coat': 4,
    'Sandal': 5,
    'Shirt': 6,
    'Sneaker': 7,
    'Bag': 8,
    'Ankle-boot': 9,
}

@st.cache_resource
def get_available_checkpoints():
    paths = glob.glob("results/**/ckpt.pt", recursive=True)
    paths += glob.glob("results/**/*.pth", recursive=True)
    paths += glob.glob("results/**/*.pt", recursive=True)
    return list(set(paths))

def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt['config']
    state_dict = ckpt['model']
    
    # Extract dimensions from the saved model weights instead of config,
    # because train_forget.py prunes the model without updating the config's h_dim.
    h_dim1 = state_dict['fc1.weight'].shape[0]
    h_dim2 = state_dict['fc2.weight'].shape[0]
    
    vae = OneHotCVAE(x_dim=config.x_dim, h_dim1=h_dim1, h_dim2=h_dim2, z_dim=config.z_dim)
    vae.load_state_dict(state_dict)
    vae.to(device)
    vae.eval()
    return vae, config

def generate_samples(vae, config, class_idx, num_samples, device):
    with torch.no_grad():
        z = torch.randn((num_samples, config.z_dim)).to(device)
        c = (torch.ones(num_samples, dtype=torch.int64) * class_idx).to(device)
        c = F.one_hot(c, 10).float()
        
        samples = vae.decoder(z, c).view(-1, 1, 28, 28)
        return samples

st.title("Fashion MNIST - VAE Imagination Dashboard")
st.markdown("Compare the Master Model and the Amnesia Model side-by-side to see what the AI remembers and forgets.")

checkpoints = get_available_checkpoints()

col_model1, col_model2 = st.columns(2)

with col_model1:
    st.subheader("Master Model (Before)")
    master_ckpt = st.selectbox("Select Master Model Checkpoint", checkpoints, key="master")

with col_model2:
    st.subheader("Amnesia Model (After)")
    amnesia_ckpt = st.selectbox("Select Amnesia Model Checkpoint", checkpoints, key="amnesia")

st.divider()

category_name = st.selectbox("Select Clothing Category", list(FASHION_CLASSES.keys()))
num_samples = st.slider("Number of samples to generate", min_value=1, max_value=64, value=16, step=1)

if st.button("Generate Imagination", type="primary"):
    if not master_ckpt or not amnesia_ckpt:
        st.error("Please select both a Master Model and an Amnesia Model checkpoint.")
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            m_vae, m_config = load_model(master_ckpt, device)
        except Exception as e:
            st.error(f"Failed to load Master Model: {e}")
            m_vae = None
            
        try:
            a_vae, a_config = load_model(amnesia_ckpt, device)
        except Exception as e:
            st.error(f"Failed to load Amnesia Model: {e}")
            a_vae = None
            
        if m_vae and a_vae:
            class_idx = FASHION_CLASSES[category_name]
            
            m_samples = generate_samples(m_vae, m_config, class_idx, num_samples, device)
            a_samples = generate_samples(a_vae, a_config, class_idx, num_samples, device)
            
            # create grids
            m_grid = make_grid(m_samples, nrow=int(np.ceil(np.sqrt(num_samples))), padding=2, normalize=True).cpu().permute(1, 2, 0).numpy()
            a_grid = make_grid(a_samples, nrow=int(np.ceil(np.sqrt(num_samples))), padding=2, normalize=True).cpu().permute(1, 2, 0).numpy()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"### Master Model's Idea of **{category_name}**")
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.imshow(m_grid)
                ax.axis('off')
                st.pyplot(fig)
                
            with col2:
                st.markdown(f"### Amnesia Model's Idea of **{category_name}**")
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.imshow(a_grid)
                ax.axis('off')
                st.pyplot(fig)
