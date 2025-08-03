#!/usr/bin/env python3

# Enhanced NumPy compatibility patch
try:
    import numpy._core as numpy_core
except ImportError:
    import numpy
    import types
    import sys
    
    numpy._core = types.ModuleType('numpy._core')
    for attr_name in dir(numpy.core):
        if not attr_name.startswith('_'):
            attr = getattr(numpy.core, attr_name)
            setattr(numpy._core, attr_name, attr)
    
    if hasattr(numpy.core, 'multiarray'):
        numpy._core.multiarray = types.ModuleType('numpy._core.multiarray')
        for attr_name in dir(numpy.core.multiarray):
            if not attr_name.startswith('_'):
                attr = getattr(numpy.core.multiarray, attr_name)
                setattr(numpy._core.multiarray, attr_name, attr)
    
    sys.modules['numpy._core'] = numpy._core
    if hasattr(numpy._core, 'multiarray'):
        sys.modules['numpy._core.multiarray'] = numpy._core.multiarray
    
    print("✓ Applied enhanced numpy._core compatibility patch")

import os
import sys
import torch
from pathlib import Path
from PIL import Image

# Add ASVR path
asvr_path = os.path.abspath("/home/v-zimowen/ASVR")
if asvr_path not in sys.path:
    sys.path.insert(0, asvr_path)

from hydit.config import get_args
from hydit.inference_asvr import End2End

def diagnose_attention_weights():
    """诊断attention权重和计算过程"""
    print("="*60)
    print("诊断ASVR ATTENTION权重和计算")
    print("="*60)
    
    # 1. 初始化模型
    print("\n1. 初始化模型...")
    args = get_args()
    gen = End2End(args, Path(args.model_root))
    
    # 2. 检查kv_proj_ip_adapter权重
    print("\n2. 检查kv_proj_ip_adapter权重...")
    
    attention_layers = []
    for name, module in gen.model.named_modules():
        if hasattr(module, 'kv_proj_ip_adapter'):
            attention_layers.append((name, module))
    
    print(f"   找到 {len(attention_layers)} 个attention层")
    
    # 检查前几个层的权重
    for i, (name, module) in enumerate(attention_layers[:3]):
        kv_proj = module.kv_proj_ip_adapter
        print(f"\n   层 {i+1}: {name}")
        print(f"     输入维度: {kv_proj.in_features}")
        print(f"     输出维度: {kv_proj.out_features}")
        print(f"     权重形状: {kv_proj.weight.shape}")
        print(f"     权重dtype: {kv_proj.weight.dtype}")
        print(f"     权重范围: [{kv_proj.weight.min().item():.6f}, {kv_proj.weight.max().item():.6f}]")
        print(f"     权重均值: {kv_proj.weight.mean().item():.6f}")
        print(f"     权重标准差: {kv_proj.weight.std().item():.6f}")
        
        # 检查权重是否是随机初始化的（通常标准差较大）
        weight_std = kv_proj.weight.std().item()
        if weight_std > 0.1:
            print(f"     ⚠️  权重标准差较大 ({weight_std:.6f})，可能是随机初始化")
        else:
            print(f"     ✓ 权重标准差正常 ({weight_std:.6f})")
    
    # 3. 测试图片特征是否到达attention层
    print("\n3. 测试图片特征传递...")
    
    # Hook函数来捕获attention计算
    attention_calls = []
    
    def attention_hook(module, input, output):
        if len(input) >= 3:  # x, y, z (图片特征)
            z = input[2]  # 图片特征
            if z is not None:
                attention_calls.append({
                    'module_name': module.__class__.__name__,
                    'z_shape': z.shape,
                    'z_dtype': z.dtype,
                    'z_mean': z.mean().item(),
                    'z_std': z.std().item(),
                    'z_min': z.min().item(),
                    'z_max': z.max().item()
                })
    
    # 注册hook
    hooks = []
    for name, module in gen.model.named_modules():
        if 'attn2' in name and hasattr(module, 'forward'):
            hook = module.register_forward_hook(attention_hook)
            hooks.append(hook)
    
    # 生成一张图片
    print("   生成测试图片...")
    img = Image.open("/home/v-zimowen/image.png").convert("RGB")
    
    try:
        result = gen.predict(
            user_prompt="测试",
            image=img,
            t_scale=1.0,
            i_scale=1.0,
            height=1024,
            width=1024,
            seed=42,
            infer_steps=1,  # 只用1步来快速测试
            guidance_scale=6.0,
            batch_size=1
        )
        
        print(f"   生成完成，捕获到 {len(attention_calls)} 次attention调用")
        
        # 分析attention调用
        if attention_calls:
            print("   attention层接收到的图片特征:")
            for i, call in enumerate(attention_calls[:5]):  # 只显示前5个
                print(f"     调用 {i+1}: {call['module_name']}")
                print(f"       形状: {call['z_shape']}")
                print(f"       数据类型: {call['z_dtype']}")
                print(f"       统计: 均值={call['z_mean']:.6f}, 标准差={call['z_std']:.6f}")
                print(f"       范围: [{call['z_min']:.6f}, {call['z_max']:.6f}]")
        else:
            print("   ❌ 没有检测到图片特征传递到attention层！")
            
    except Exception as e:
        print(f"   ❌ 生成过程出错: {e}")
    finally:
        # 清理hooks
        for hook in hooks:
            hook.remove()
    
    # 4. 检查i_scale是否生效
    print("\n4. 检查i_scale参数...")
    
    # 检查attention层的forward函数是否正确处理i_scale
    sample_attn = attention_layers[0][1] if attention_layers else None
    if sample_attn:
        # 检查forward方法的源码（如果可能）
        forward_method = getattr(sample_attn, 'forward', None)
        if forward_method:
            print("   ✓ attention层有forward方法")
            # 可以通过检查方法签名来验证是否支持i_scale
            import inspect
            try:
                sig = inspect.signature(forward_method)
                params = list(sig.parameters.keys())
                print(f"   forward方法参数: {params}")
                if 'i_scale' in params:
                    print("   ✓ i_scale参数存在")
                else:
                    print("   ❌ i_scale参数不存在！")
            except Exception as e:
                print(f"   无法检查方法签名: {e}")
    
    print("\n" + "="*60)
    print("诊断完成")
    print("="*60)

if __name__ == "__main__":
    diagnose_attention_weights()
