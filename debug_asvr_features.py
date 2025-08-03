#!/usr/bin/env python3

# Enhanced NumPy compatibility patch for numpy._core issue (based on working test)
try:
    import numpy._core as numpy_core
except ImportError:
    # For older numpy versions, create a complete numpy._core mapping
    import numpy
    import types
    import sys
    
    # Create numpy._core module
    numpy._core = types.ModuleType('numpy._core')
    
    # Map all numpy.core attributes to numpy._core
    for attr_name in dir(numpy.core):
        if not attr_name.startswith('_'):
            attr = getattr(numpy.core, attr_name)
            setattr(numpy._core, attr_name, attr)
    
    # Specifically handle multiarray module - create it as a proper module
    if hasattr(numpy.core, 'multiarray'):
        numpy._core.multiarray = types.ModuleType('numpy._core.multiarray')
        # Copy all attributes from numpy.core.multiarray to numpy._core.multiarray
        for attr_name in dir(numpy.core.multiarray):
            if not attr_name.startswith('_'):
                attr = getattr(numpy.core.multiarray, attr_name)
                setattr(numpy._core.multiarray, attr_name, attr)
    
    # Register the modules
    sys.modules['numpy._core'] = numpy._core
    if hasattr(numpy._core, 'multiarray'):
        sys.modules['numpy._core.multiarray'] = numpy._core.multiarray
    
    print("✓ Applied enhanced numpy._core compatibility patch")

import torch
import sys
import os
from PIL import Image
import numpy as np

# Add ASVR path
asvr_path = os.path.abspath("/home/v-zimowen/ASVR")
if asvr_path not in sys.path:
    sys.path.insert(0, asvr_path)

from asvr.model.multimodal_encoder.rqsiglip_encoder import RQVAESIGLIPTransformerVisionTower

def test_asvr_features():
    """测试ASVR tokenizer对不同图片是否产生不同特征"""
    
    # Setup ASVR tokenizer
    model_config_path = "/blob/model_zoo/vision_tower_RVQ8_False_1152_epoch_6"
    model_weights_path = "/blob/model_zoo/epoch_6.pt"
    
    print("Loading ASVR tokenizer...")
    asvr_tokenizer = RQVAESIGLIPTransformerVisionTower(
        model_name_or_path=model_config_path,
        weights_path=model_weights_path,
        delay_load=False
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    asvr_tokenizer = asvr_tokenizer.to(device)
    asvr_tokenizer.eval()
    
    # Test different images
    test_images = [
        "/home/v-zimowen/image.png",
        "/home/v-zimowen/temp_condition_2.png"
    ]
    
    features = []
    for i, img_path in enumerate(test_images):
        print(f"\nProcessing image {i+1}: {img_path}")
        
        # Load and preprocess image
        img = Image.open(img_path).convert("RGB")
        img_tensor = asvr_tokenizer.image_processor(img, return_tensors="pt")["pixel_values"]
        img_tensor = img_tensor.to(device)
        
        print(f"  Input shape: {img_tensor.shape}")
        print(f"  Input dtype: {img_tensor.dtype}")
        
        # Convert to bfloat16 to match ASVR tokenizer's expected dtype
        img_tensor = img_tensor.to(torch.bfloat16)
        print(f"  Converted to dtype: {img_tensor.dtype}")
        
        # Get ASVR features
        with torch.no_grad():
            output = asvr_tokenizer(img_tensor)
            visual_features, semantic_features, visual_tokens, semantic_tokens = output
            
            print(f"  Semantic features shape: {semantic_features.shape}")
            print(f"  Semantic features dtype: {semantic_features.dtype}")
            print(f"  Feature mean: {semantic_features.mean().item():.6f}")
            print(f"  Feature std: {semantic_features.std().item():.6f}")
            print(f"  Feature range: [{semantic_features.min().item():.6f}, {semantic_features.max().item():.6f}]")
            
            features.append(semantic_features.cpu())
    
    # Compare features
    print("\n" + "="*50)
    print("FEATURE COMPARISON")
    print("="*50)
    
    if len(features) >= 2:
        feat1, feat2 = features[0], features[1]
        
        # Check if features are identical
        are_identical = torch.allclose(feat1, feat2, atol=1e-6)
        print(f"Features identical: {are_identical}")
        
        # Calculate difference
        diff = torch.abs(feat1 - feat2)
        print(f"Max difference: {diff.max().item():.8f}")
        print(f"Mean difference: {diff.mean().item():.8f}")
        
        # Calculate cosine similarity
        feat1_flat = feat1.flatten()
        feat2_flat = feat2.flatten()
        cos_sim = torch.nn.functional.cosine_similarity(feat1_flat.unsqueeze(0), feat2_flat.unsqueeze(0))
        print(f"Cosine similarity: {cos_sim.item():.6f}")
        
        if are_identical:
            print("❌ PROBLEM: Features are identical for different images!")
        else:
            print("✓ Good: Features are different for different images")
    
if __name__ == "__main__":
    test_asvr_features()
