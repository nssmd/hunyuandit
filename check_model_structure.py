#!/usr/bin/env python3

import os
import sys
import torch
from pathlib import Path

# Enhanced NumPy compatibility patch
try:
    import numpy._core as numpy_core
except ImportError:
    import numpy
    import types
    
    # Create numpy._core module
    numpy._core = types.ModuleType('numpy._core')
    
    # Map all numpy.core attributes to numpy._core
    for attr_name in dir(numpy.core):
        if not attr_name.startswith('_'):
            attr = getattr(numpy.core, attr_name)
            setattr(numpy._core, attr_name, attr)
    
    # Specifically handle multiarray module
    if hasattr(numpy.core, 'multiarray'):
        numpy._core.multiarray = types.ModuleType('numpy._core.multiarray')
        for attr_name in dir(numpy.core.multiarray):
            if not attr_name.startswith('_'):
                attr = getattr(numpy.core.multiarray, attr_name)
                setattr(numpy._core.multiarray, attr_name, attr)
    
    # Register the modules
    sys.modules['numpy._core'] = numpy._core
    if hasattr(numpy._core, 'multiarray'):
        sys.modules['numpy._core.multiarray'] = numpy._core.multiarray
    
    print("✓ Applied enhanced numpy._core compatibility patch")

# Add ASVR path
asvr_path = os.path.abspath("/home/v-zimowen/ASVR")
if asvr_path not in sys.path:
    sys.path.insert(0, asvr_path)

try:
    from asvr.model.multimodal_encoder.rqsiglip_encoder import RQVAESIGLIPTransformerVisionTower
    print("✓ ASVR import successful")
except ImportError as e:
    print(f"❌ ASVR not available: {e}")

from hydit.config import get_args
from hydit.inference_asvr import End2End

def check_model_structure():
    """检查模型结构，特别是attention层"""
    print("="*60)
    print("检查模型结构和attention层")
    print("="*60)
    
    # 设置参数
    args = get_args()
    
    # 初始化模型
    print("\n1. 初始化模型...")
    gen = End2End(args, Path(args.model_root))
    
    print("\n2. 检查模型结构...")
    
    # 统计所有层
    total_layers = 0
    attention_layers = 0
    kv_proj_layers = 0
    
    def check_module(module, name="", level=0):
        nonlocal total_layers, attention_layers, kv_proj_layers
        
        indent = "  " * level
        total_layers += 1
        
        # 检查是否是attention相关的层
        if 'attn' in name.lower() or 'attention' in module.__class__.__name__.lower():
            attention_layers += 1
            print(f"{indent}[ATTN] {name}: {module.__class__.__name__}")
            
            # 检查是否有kv_proj_ip_adapter
            if hasattr(module, 'kv_proj_ip_adapter'):
                kv_proj_layers += 1
                kv_proj = module.kv_proj_ip_adapter
                print(f"{indent}  ✓ 找到 kv_proj_ip_adapter:")
                print(f"{indent}    - 输入维度: {kv_proj.in_features}")
                print(f"{indent}    - 输出维度: {kv_proj.out_features}")
                print(f"{indent}    - 权重形状: {kv_proj.weight.shape}")
                print(f"{indent}    - 权重dtype: {kv_proj.weight.dtype}")
                print(f"{indent}    - 权重均值: {kv_proj.weight.mean().item():.6f}")
                print(f"{indent}    - 权重标准差: {kv_proj.weight.std().item():.6f}")
                
                # 检查权重是否是训练过的
                weight_std = kv_proj.weight.std().item()
                if weight_std > 0.1:
                    print(f"{indent}    ⚠️  权重标准差较大，可能是随机初始化")
                else:
                    print(f"{indent}    ✓ 权重标准差正常，可能是训练过的")
        
        # 递归检查子模块
        for child_name, child_module in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            check_module(child_module, full_name, level + 1)
    
    # 检查整个模型
    check_module(gen.model, "model")
    
    print(f"\n3. 统计结果:")
    print(f"   总层数: {total_layers}")
    print(f"   attention相关层数: {attention_layers}")
    print(f"   包含kv_proj_ip_adapter的层数: {kv_proj_layers}")
    
    if kv_proj_layers == 0:
        print("   ❌ 没有找到任何kv_proj_ip_adapter层!")
        print("   可能原因:")
        print("   - modify_model_for_asvr()没有正确执行")
        print("   - 模型结构不符合预期")
        print("   - ASVR checkpoint没有正确加载")
    else:
        print(f"   ✓ 找到了 {kv_proj_layers} 个kv_proj_ip_adapter层")
    
    print("\n4. 检查is_ipa标志...")
    print(f"   模型的is_ipa标志: {gen.model.is_ipa}")
    
    if not gen.model.is_ipa:
        print("   ❌ is_ipa为False，这意味着模型不会使用图片特征!")
    else:
        print("   ✓ is_ipa为True，模型应该会使用图片特征")

if __name__ == "__main__":
    check_model_structure()
