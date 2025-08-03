#!/usr/bin/env python3
"""
使用真实图片分析ASVR cross-attention模式，检查是否存在重复pattern问题
"""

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
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os
from PIL import Image
import torchvision.transforms as transforms
import traceback

# 添加项目路径
sys.path.append('/home/v-zimowen/HunyuanDiT')

from hydit.config import get_args
from hydit.modules.models import HUNYUAN_DIT_MODELS

# ASVR imports
try:
    # 添加ASVR路径到系统路径
    asvr_path = os.path.abspath("/home/v-zimowen/ASVR")
    if asvr_path not in sys.path:
        sys.path.insert(0, asvr_path)
    
    from asvr.model.multimodal_encoder.rqsiglip_encoder import RQVAESIGLIPTransformerVisionTower
    ASVR_AVAILABLE = True
    print("✓ ASVR import successful")
except ImportError as e:
    print(f"❌ ASVR not available: {e}")
    ASVR_AVAILABLE = False

def analyze_real_image_attention():
    """使用真实图片分析ASVR cross-attention模式"""
    
    print("🔍 分析真实图片的ASVR cross-attention模式...")
    
    # 1. 设置ASVR tokenizer
    asvr_tokenizer = setup_asvr_tokenizer()
    if asvr_tokenizer is None:
        return
    
    # 2. 加载和预处理真实图片
    image_path = "/home/v-zimowen/temp_condition_2.png"  # 你提供的圣诞老人图片
    if not os.path.exists(image_path):
        print(f"❌ 图片不存在: {image_path}")
        return
    
    print(f"📸 加载图片: {image_path}")
    real_asvr_features = process_real_image(image_path, asvr_tokenizer)
    if real_asvr_features is None:
        return
    
    # 3. 加载DiT模型
    args = get_args([
        '--model-root', '/blob/dit/hunyuan-dit',
        '--model', 'DiT-g/2',
        '--image-size', '1024',
        '--infer-mode', 'torch'
    ])
    args.is_ipa = True
    
    print("🏗️ 创建HunyuanDiT模型...")
    latent_size = (128, 128)  # 1024/8
    model = HUNYUAN_DIT_MODELS[args.model](
        args,
        input_size=latent_size,
        log_fn=print,
    )
    
    # 4. 修改模型结构以支持ASVR (仿照推理脚本)
    modify_model_for_asvr(model)
    
    # 5. 加载ASVR checkpoint
    load_asvr_checkpoint(model)
    
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # 确保模型使用float32
    model = model.float()
    
    real_asvr_features = real_asvr_features.to(device)
    
    # 5. 分析cross-attention
    analyze_cross_attention_with_real_data(model, real_asvr_features, device)


def setup_asvr_tokenizer():
    """设置ASVR tokenizer - 仿照推理脚本的方式"""
    if not ASVR_AVAILABLE:
        print("❌ ASVR不可用")
        return None
    
    print("🔧 设置ASVR tokenizer...")
    
    # ASVR paths - 使用 blob 路径
    model_config_path = "/blob/model_zoo/vision_tower_RVQ8_False_1152_epoch_6"
    model_weights_path = "/blob/model_zoo/epoch_6.pt"
    
    # Check if paths exist
    if not os.path.exists(model_config_path):
        print(f"❌ ASVR config path not found: {model_config_path}")
        return None
    if not os.path.exists(model_weights_path):
        print(f"❌ ASVR weights not found: {model_weights_path}")
        return None
    
    # 验证文件完整性
    file_size = os.path.getsize(model_weights_path)
    print(f"  ASVR model file size: {file_size / (1024*1024*1024):.2f} GB")
    
    try:
        print(f"  Creating ASVR tokenizer with delay_load=True...")
        print(f"  Config path: {model_config_path}")
        print(f"  Weights path: {model_weights_path}")
        
        # 使用测试文件中验证的方式直接创建RQVAESIGLIPTransformerVisionTower
        asvr_tokenizer = RQVAESIGLIPTransformerVisionTower(
            model_name_or_path=model_config_path,
            weights_path=model_weights_path,
            delay_load=True  # 延迟加载权重，避免段错误
        )
        
        # 存储权重路径供后续使用
        asvr_tokenizer.weights_path = model_weights_path
        
        print("✓ ASVR tokenizer created successfully (delayed loading)")
        print(f"  - is_loaded: {asvr_tokenizer.is_loaded}")
        print(f"  - hidden_size: {asvr_tokenizer.config.hidden_size}")
        print(f"  - image_tokens: {asvr_tokenizer.image_tokens}")
        
        return asvr_tokenizer
        
    except Exception as e:
        print(f"❌ ASVR tokenizer创建失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def process_real_image(image_path, asvr_tokenizer):
    """处理真实图片，得到ASVR features"""
    
    print(f"🖼️ 处理图片: {image_path}")
    
    try:
        # 加载图片
        image = Image.open(image_path).convert('RGB')
        print(f"  原始图片尺寸: {image.size}")
        
        # ASVR预处理 (通常是384x384)
        transform = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        image_tensor = transform(image).unsqueeze(0)  # (1, 3, 384, 384)
        print(f"  预处理后形状: {image_tensor.shape}")
        
        # 如果是延迟加载，现在加载权重
        if hasattr(asvr_tokenizer, 'weights_path') and not asvr_tokenizer.is_loaded:
            print("📥 开始加载ASVR权重...")
            try:
                # 移动到GPU后再加载权重
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                asvr_tokenizer = asvr_tokenizer.to(device)
                
                state_dict = torch.load(asvr_tokenizer.weights_path, map_location=device)
                asvr_tokenizer.load_state_dict(state_dict, strict=False)
                asvr_tokenizer.is_loaded = True
                print("✓ ASVR权重加载成功")
            except Exception as e:
                print(f"❌ ASVR权重加载失败: {e}")
                return None
        else:
            # 移动到GPU
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            asvr_tokenizer = asvr_tokenizer.to(device)
        
        asvr_tokenizer.eval()
        
        # 移动图像tensor到正确设备
        image_tensor = image_tensor.to(device)
        
        # 转换为bfloat16以匹配ASVR模型
        if image_tensor.dtype != torch.bfloat16:
            image_tensor = image_tensor.to(torch.bfloat16)
        
        # 通过ASVR提取特征
        with torch.no_grad():
            output = asvr_tokenizer(image_tensor)
            
            if len(output) >= 4:
                visual_features, semantic_features, visual_tokens, semantic_tokens = output
                # 使用semantic features (B, 729, 1152)
                asvr_features = semantic_features
                
                print(f"✓ ASVR特征提取成功: {asvr_features.shape}")
                print(f"  - 类型: {asvr_features.dtype}")
                
                # 转换为float32用于后续处理
                asvr_features = asvr_features.to(torch.float32)
                
                return asvr_features
            else:
                print(f"❌ ASVR输出格式错误: {len(output)} < 4")
                return None
                
    except Exception as e:
        print(f"❌ 图片处理失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def modify_model_for_asvr(model):
    """修改模型的kv_proj_ip_adapter以处理ASVR维度 (1152 -> 2*qdim)"""
    
    def replace_kv_proj_ip_adapter(module, name=""):
        for child_name, child in module.named_children():
            full_name = f"{name}.{child_name}" if name else child_name
            
            if child_name == 'attn2' and hasattr(child, 'kv_proj_ip_adapter'):
                old_layer = child.kv_proj_ip_adapter
                
                # 获取原始参数
                out_features = old_layer.out_features  # 2 * qdim
                bias = old_layer.bias is not None
                device = old_layer.weight.device
                dtype = old_layer.weight.dtype
                
                # 创建新的层：1152 -> 2*qdim
                new_layer = torch.nn.Linear(1152, out_features, bias=bias, device=device, dtype=dtype)
                
                # 随机初始化新层的权重
                torch.nn.init.xavier_uniform_(new_layer.weight)
                if bias:
                    torch.nn.init.zeros_(new_layer.bias)
                
                # 替换层
                child.kv_proj_ip_adapter = new_layer
                
                print(f"  ✓ 替换 {full_name}.kv_proj_ip_adapter: {old_layer.in_features} -> {new_layer.in_features}")
            
            # 递归处理子模块
            replace_kv_proj_ip_adapter(child, full_name)
    
    print("🔧 修改模型结构以支持ASVR...")
    # 执行替换
    replace_kv_proj_ip_adapter(model)


def load_asvr_checkpoint(model):
    """加载ASVR checkpoint"""
    
    asvr_checkpoint_path = "/blob/log_EXP/039-dit_g2_asvr_1024p/checkpoints/0003700.pt"
    
    if os.path.exists(asvr_checkpoint_path):
        print(f"📦 加载ASVR checkpoint: {asvr_checkpoint_path}")
        try:
            checkpoint = torch.load(asvr_checkpoint_path, map_location='cpu')
            
            # 只加载匹配的参数
            model_state = model.state_dict()
            loaded_params = 0
            
            for name, param in checkpoint.items():
                if name in model_state and model_state[name].shape == param.shape:
                    model_state[name].copy_(param)
                    loaded_params += 1
                    print(f"  ✓ {name}: {param.shape}")
            
            print(f"✓ 成功加载 {loaded_params} 个ASVR参数")
            
        except Exception as e:
            print(f"❌ Checkpoint加载失败: {e}")
    else:
        print(f"⚠️  ASVR checkpoint不存在，使用随机初始化")


def analyze_cross_attention_with_real_data(model, asvr_features, device):
    """分析真实数据的cross-attention模式"""
    
    print("🔍 分析cross-attention模式...")
    
    batch_size = asvr_features.shape[0]
    
    # 计算RoPE参数 - 仿照推理脚本
    from hydit.modules.posemb_layers import get_2d_rotary_pos_embed, get_fill_resize_and_crop
    
    # 计算图像的RoPE
    height, width = 1024, 1024  # 目标图像尺寸
    patch_size = 2  # DiT-g/2的patch size
    head_size = 88  # hidden_size // num_heads = 1408 // 16
    
    th = height // 8 // patch_size  # 128 // 2 = 64
    tw = width // 8 // patch_size   # 128 // 2 = 64
    base_size = 512 // 8 // patch_size  # 32
    
    start, stop = get_fill_resize_and_crop((th, tw), base_size)
    sub_args = [start, stop, (th, tw)]
    freqs_cis_img = get_2d_rotary_pos_embed(head_size, *sub_args)
    
    # 提取cos和sin分量
    cos_cis_img = freqs_cis_img[0] if freqs_cis_img else torch.zeros(batch_size, 128*128, head_size, device=device, dtype=torch.float32)
    sin_cis_img = freqs_cis_img[1] if freqs_cis_img else torch.zeros(batch_size, 128*128, head_size, device=device, dtype=torch.float32)
    
    print(f"  RoPE计算完成: cos={cos_cis_img.shape}, sin={sin_cis_img.shape}")
    
    # 使用 float16 与inference_asvr.py保持一致
    model_dtype = torch.float16
    print(f"  使用数据类型: {model_dtype}")
    
    # 准备输入数据
    text_features = torch.randn(batch_size, 77, 1024, device=device, dtype=model_dtype)
    text_mask = torch.ones(batch_size, 77, device=device, dtype=torch.bool)
    text_features_t5 = torch.randn(batch_size, 256, 2048, device=device, dtype=model_dtype)
    text_mask_t5 = torch.ones(batch_size, 256, device=device, dtype=torch.bool)
    latents = torch.randn(batch_size, 4, 128, 128, device=device, dtype=model_dtype)
    t = torch.randint(0, 1000, (batch_size,), device=device)
    
    # 确保ASVR特征使用模型数据类型
    asvr_features = asvr_features.to(model_dtype)
    cos_cis_img = cos_cis_img.to(dtype=model_dtype)
    sin_cis_img = sin_cis_img.to(dtype=model_dtype)
    
    print(f"  ASVR特征数据类型: {asvr_features.dtype}")
    print(f"  latents数据类型: {latents.dtype}")
    
    # 收集真正的attention权重
    text_attention_weights = {}  # attn: image_latents -> text
    asvr_attention_weights = {}  # attn_2: image_latents -> asvr
    
    def create_attention_hook(layer_name):
        """创建hook来捕获attention权重矩阵"""
        def hook_fn(module, input_args, output):
            # 我们需要修改FlashCrossMHAModified的forward方法来暴露attention权重
            # 这里暂时保存输出，稍后我们会修改forward方法
            pass
        return hook_fn
    
    # 更好的方法：直接修改forward方法来获取attention权重
    def patch_attention_forward():
        """修补FlashCrossMHAModified的forward方法来捕获attention权重"""
        
        original_forwards = {}
        
        def create_patched_forward(layer_name, original_forward):
            def patched_forward(x, y, z, t_scale, i_scale, freqs_cis_img=None, is_ipa=False):
                # 获取模块对象 - 从闭包中获取
                module = None
                for name, mod in model.named_modules():
                    if name == layer_name:
                        module = mod
                        break
                
                if module is None:
                    # 如果找不到模块，调用原始forward
                    return original_forward(x, y, z, t_scale, i_scale, freqs_cis_img, is_ipa)
                
                # 调用原始forward但捕获attention权重
                b, s1, c = x.shape
                s2 = y.shape[1] if y is not None else 0
                s3 = z.shape[1] if z is not None and hasattr(z, 'shape') else 0
                
                # 复制原始forward逻辑来获取attention权重
                
                # Text attention部分
                q = module.q_proj(x).view(b, s1, module.num_heads, module.head_dim)
                kv = module.kv_proj(y).view(b, s2, 2, module.num_heads, module.head_dim)
                k, v = kv.unbind(dim=2)
                q = module.q_norm(q)
                k = module.k_norm(k)
                
                # Apply RoPE if needed
                if freqs_cis_img is not None:
                    from hydit.modules.posemb_layers import apply_rotary_emb
                    qq, _ = apply_rotary_emb(q, None, freqs_cis_img)
                    q = qq
                
                # 计算text attention权重
                q_scaled = q * module.scale
                q_t = q_scaled.transpose(-2, -3).contiguous()  # B, H, L1, C
                k_t = k.permute(0, 2, 3, 1).contiguous()  # B, H, C, L2
                attn = q_t.float() @ k_t.float()  # B, H, L1, L2
                attn = attn.softmax(dim=-1).to(q.dtype)
                attn = module.attn_drop(attn)
                
                # 保存text attention权重
                text_attention_weights[layer_name] = attn.detach().cpu()
                
                x_out = attn @ v.transpose(-2, -3)  # B, H, L1, C
                context = x_out.transpose(1, 2)  # B, L1, H, C
                
                # ASVR attention部分
                if is_ipa and z is not None and hasattr(z, 'shape'):
                    kv_2 = module.kv_proj_ip_adapter(z).view(b, s3, 2, module.num_heads, module.head_dim)
                    k_2, v_2 = kv_2.unbind(dim=2)
                    k_2 = module.k_norm_ip_adapter(k_2)
                    k_2 = k_2.permute(0, 2, 3, 1).contiguous()  # B, H, C, L3
                    
                    attn_2 = q_t @ k_2  # B, H, L1, L3
                    attn_2 = attn_2.softmax(dim=-1).half()
                    
                    # 保存ASVR attention权重
                    asvr_attention_weights[layer_name] = attn_2.detach().cpu()
                    
                    x_2 = attn_2 @ v_2.transpose(-2, -3)
                    context_2 = x_2.transpose(1, 2)
                    context = context * t_scale + context_2 * i_scale
                
                context = context.contiguous().view(b, s1, -1)
                out = module.out_proj(context)
                out = module.proj_drop(out)
                
                return (out,)
            
            return patched_forward
        
        # 给所有attn2层打补丁
        patched_layers = []
        for name, module in model.named_modules():
            if 'attn2' in name and hasattr(module, 'forward') and hasattr(module, 'q_proj'):
                original_forwards[name] = module.forward
                module.forward = create_patched_forward(name, module.forward)
                patched_layers.append((name, module))
                print(f"  ✓ 修补层: {name}")
        
        return patched_layers, original_forwards
    
    # 运行模型
    with torch.no_grad():
        model = model.half()
        
        # 修补forward方法
        patched_layers, original_forwards = patch_attention_forward()
        
        try:
            print("🚀 运行模型前向传播...")
            
            model_kwargs = {
                'encoder_hidden_states': text_features,
                'text_embedding_mask': text_mask,
                'img_clip_embedding': asvr_features,
                'encoder_hidden_states_t5': text_features_t5,
                'text_embedding_mask_t5': text_mask_t5,
                'image_meta_size': None,
                'style': None,
                'cos_cis_img': cos_cis_img,
                'sin_cis_img': sin_cis_img,
            }
            
            print(f"  latents: {latents.dtype}")
            print(f"  asvr_features: {asvr_features.dtype}")
            
            output = model(latents, t, **model_kwargs)
            print("✓ 模型运行成功")
            
            # 分析真正的attention权重
            analyze_attention_weights(text_attention_weights, asvr_attention_weights, asvr_features)
            
        except Exception as e:
            print(f"❌ 模型运行失败: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            # 恢复原始forward方法
            for name, module in patched_layers:
                if name in original_forwards:
                    module.forward = original_forwards[name]


def analyze_attention_weights(text_attention_weights, asvr_attention_weights, asvr_features):
    """分析真正的cross-attention权重矩阵"""
    
    print("📊 分析真正的cross-attention权重...")
    
    output_dir = Path("/home/v-zimowen/HunyuanDiT/real_image_attention_analysis")
    output_dir.mkdir(exist_ok=True)
    
    # 1. 可视化文本attention权重
    print("\n🔤 分析Text Cross-Attention:")
    for layer_name, attn_weights in text_attention_weights.items():
        print(f"  层 {layer_name}: {attn_weights.shape}")
        
        if attn_weights.dim() == 4:  # (B, H, L1, L2)
            # 取第一个batch和第一个head
            attn_map = attn_weights[0, 0].cpu().numpy()  # (L1, L2)
            
            # L1 = 16384 (128x128 image patches), L2 = 77 (text tokens)
            visualize_cross_attention_map(
                attn_map, 
                f"{layer_name}_text_attention",
                "Image Patches -> Text Tokens",
                output_dir,
                reshape_query=(128, 128)  # 将image patches重塑为2D
            )
    
    # 2. 可视化ASVR attention权重
    print("\n🎨 分析ASVR Cross-Attention:")
    for layer_name, attn_weights in asvr_attention_weights.items():
        print(f"  层 {layer_name}: {attn_weights.shape}")
        
        if attn_weights.dim() == 4:  # (B, H, L1, L3)
            # 取第一个batch和第一个head
            attn_map = attn_weights[0, 0].cpu().numpy()  # (L1, L3)
            
            # L1 = 16384 (128x128 image patches), L3 = 729 (27x27 ASVR tokens)
            visualize_cross_attention_map(
                attn_map, 
                f"{layer_name}_asvr_attention",
                "Image Patches -> ASVR Tokens",
                output_dir,
                reshape_query=(128, 128),  # 将image patches重塑为2D
                reshape_key=(27, 27)       # 将ASVR tokens重塑为2D
            )
            
            # 检测重复模式
            repetition_score = detect_attention_repetition(attn_map)
            print(f"    重复模式得分: {repetition_score:.4f}")
    
    # 3. 比较多头attention
    analyze_multi_head_attention(asvr_attention_weights, output_dir)
    
    # 4. 分析attention热点
    analyze_attention_hotspots(asvr_attention_weights, output_dir)
    
    print(f"✅ Attention权重分析完成，结果保存在: {output_dir}")


def visualize_cross_attention_map(attn_map, name, title, output_dir, reshape_query=None, reshape_key=None):
    """可视化cross-attention权重矩阵"""
    
    print(f"  🎨 可视化: {name}")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. 原始attention矩阵
    im1 = axes[0].imshow(attn_map, cmap='viridis', aspect='auto')
    axes[0].set_title(f'{title}\nFull Matrix {attn_map.shape}')
    axes[0].set_xlabel('Key Tokens')
    axes[0].set_ylabel('Query Tokens')
    plt.colorbar(im1, ax=axes[0])
    
    # 2. Query维度的平均attention (每个query position关注key的平均强度)
    if reshape_query is not None:
        query_attention = attn_map.mean(axis=1).reshape(reshape_query)  # 平均每个query关注所有key的强度
        im2 = axes[1].imshow(query_attention, cmap='hot')
        axes[1].set_title('Query Attention\n(avg attention per query)')
    else:
        query_attention = attn_map.mean(axis=1)
        axes[1].plot(query_attention)
        axes[1].set_title('Query Attention\n(avg per query)')
    
    # 3. Key维度的平均attention (每个key被关注的平均强度)
    if reshape_key is not None:
        key_attention = attn_map.mean(axis=0).reshape(reshape_key)  # 平均每个key被所有query关注的强度
        im3 = axes[2].imshow(key_attention, cmap='hot')
        axes[2].set_title('Key Attention\n(avg attention per key)')
    else:
        key_attention = attn_map.mean(axis=0)
        axes[2].plot(key_attention)
        axes[2].set_title('Key Attention\n(avg per key)')
    
    for ax in axes[1:]:
        if hasattr(ax, 'images') and ax.images:
            plt.colorbar(ax.images[0], ax=ax)
    
    plt.tight_layout()
    
    safe_name = name.replace('.', '_').replace('/', '_')
    save_path = output_dir / f"{safe_name}_map.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"    ✓ 保存: {save_path}")


def detect_attention_repetition(attn_map):
    """检测attention权重中的重复模式"""
    
    # attn_map: (L1, L3) = (16384, 729) for ASVR
    query_patterns = attn_map.reshape(128, 128, -1)  # (128, 128, 729)
    
    # 计算相邻区域的相似性
    similarities = []
    patch_size = 8
    
    for i in range(0, 128 - patch_size, patch_size):
        for j in range(0, 128 - patch_size, patch_size):
            patch1 = query_patterns[i:i+patch_size, j:j+patch_size].flatten()
            
            # 与其他区域比较
            for ii in range(i + patch_size, 128 - patch_size, patch_size):
                for jj in range(0, 128 - patch_size, patch_size):
                    patch2 = query_patterns[ii:ii+patch_size, jj:jj+patch_size].flatten()
                    
                    # 计算余弦相似性
                    norm1, norm2 = np.linalg.norm(patch1), np.linalg.norm(patch2)
                    if norm1 > 0 and norm2 > 0:
                        sim = np.dot(patch1, patch2) / (norm1 * norm2)
                        similarities.append(sim)
    
    if similarities:
        # 返回高相似性的比例
        high_sim_ratio = np.mean([s for s in similarities if s > 0.8])
        return high_sim_ratio
    else:
        return 0.0


def analyze_multi_head_attention(asvr_attention_weights, output_dir):
    """分析多头attention的差异"""
    
    print("\n🔍 分析多头attention差异...")
    
    for layer_name, attn_weights in asvr_attention_weights.items():
        if attn_weights.dim() == 4:  # (B, H, L1, L3)
            batch_size, num_heads, seq_len, key_len = attn_weights.shape
            
            # 可视化前几个head
            fig, axes = plt.subplots(2, 4, figsize=(20, 10))
            fig.suptitle(f'Multi-Head Attention: {layer_name}', fontsize=16)
            
            for head_idx in range(min(8, num_heads)):
                row, col = head_idx // 4, head_idx % 4
                if row < 2:
                    attn_head = attn_weights[0, head_idx].cpu().numpy()  # (L1, L3)
                    
                    # 重塑为空间形式进行可视化
                    query_avg = attn_head.mean(axis=1).reshape(128, 128)
                    
                    im = axes[row, col].imshow(query_avg, cmap='viridis')
                    axes[row, col].set_title(f'Head {head_idx}')
                    axes[row, col].axis('off')
                    plt.colorbar(im, ax=axes[row, col])
            
            plt.tight_layout()
            
            safe_name = layer_name.replace('.', '_').replace('/', '_')
            save_path = output_dir / f"{safe_name}_multihead.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ 保存多头分析: {save_path}")


def analyze_attention_hotspots(asvr_attention_weights, output_dir):
    """分析attention的热点区域"""
    
    print("\n🔥 分析attention热点...")
    
    for layer_name, attn_weights in asvr_attention_weights.items():
        if attn_weights.dim() == 4:  # (B, H, L1, L3)
            # 平均所有head
            attn_avg = attn_weights[0].mean(dim=0).cpu().numpy()  # (L1, L3)
            
            # 找到最强的attention连接
            query_hotspots = attn_avg.max(axis=1).reshape(128, 128)  # 每个query的最大attention
            key_hotspots = attn_avg.max(axis=0).reshape(27, 27)      # 每个key的最大attention
            
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            # Query热点
            im1 = axes[0].imshow(query_hotspots, cmap='hot')
            axes[0].set_title('Query Hotspots\n(max attention per image patch)')
            axes[0].axis('off')
            plt.colorbar(im1, ax=axes[0])
            
            # Key热点
            im2 = axes[1].imshow(key_hotspots, cmap='hot')
            axes[1].set_title('Key Hotspots\n(max attention per ASVR token)')
            axes[1].axis('off')
            plt.colorbar(im2, ax=axes[1])
            
            # Attention连接强度分布
            axes[2].hist(attn_avg.flatten(), bins=50, alpha=0.7, color='blue')
            axes[2].set_title('Attention Weight Distribution')
            axes[2].set_xlabel('Attention Weight')
            axes[2].set_ylabel('Frequency')
            axes[2].set_yscale('log')
            
            plt.tight_layout()
            
            safe_name = layer_name.replace('.', '_').replace('/', '_')
            save_path = output_dir / f"{safe_name}_hotspots.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ 保存热点分析: {save_path}")


def visualize_asvr_features(asvr_features, output_dir):
    """可视化ASVR特征的空间分布"""
    
    print("🎨 可视化ASVR特征...")
    
    # asvr_features: (1, 729, 1152)
    features = asvr_features[0].cpu().numpy()  # (729, 1152)
    
    # 重塑为27x27空间布局
    spatial_features = features.reshape(27, 27, 1152)
    
    # 可视化前几个维度和统计信息
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('ASVR Features Spatial Distribution', fontsize=16)
    
    # 前几个特征维度
    for i in range(4):
        row, col = i // 3, i % 3
        if row < 2 and col < 3:
            feature_map = spatial_features[:, :, i]
            im = axes[row, col].imshow(feature_map, cmap='viridis')
            axes[row, col].set_title(f'Feature dim {i}')
            axes[row, col].axis('off')
            plt.colorbar(im, ax=axes[row, col])
    
    # 特征均值
    feature_mean = spatial_features.mean(axis=2)
    im = axes[1, 1].imshow(feature_mean, cmap='viridis')
    axes[1, 1].set_title('Feature Mean')
    axes[1, 1].axis('off')
    plt.colorbar(im, ax=axes[1, 1])
    
    # 特征方差
    feature_var = spatial_features.var(axis=2)
    im = axes[1, 2].imshow(feature_var, cmap='viridis')
    axes[1, 2].set_title('Feature Variance')
    axes[1, 2].axis('off')
    plt.colorbar(im, ax=axes[1, 2])
    
    plt.tight_layout()
    save_path = output_dir / "asvr_features_spatial.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ 保存ASVR特征可视化: {save_path}")


def visualize_attention_spatial_patterns(spatial_output, layer_name, output_dir):
    """可视化attention输出的空间模式"""
    
    h, w, d = spatial_output.shape
    
    # 选择几个特征维度进行可视化
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Attention Output: {layer_name}', fontsize=16)
    
    # 可视化前几个维度
    for i in range(min(5, d)):
        row, col = i // 3, i % 3
        if row < 2 and col < 3:
            feature_map = spatial_output[:, :, i].numpy()
            im = axes[row, col].imshow(feature_map, cmap='viridis')
            axes[row, col].set_title(f'Dim {i}')
            axes[row, col].axis('off')
            plt.colorbar(im, ax=axes[row, col])
    
    # 计算并可视化特征的空间相关性
    if d >= 1:
        center_h, center_w = h // 2, w // 2
        center_feature = spatial_output[center_h, center_w]
        
        correlation_map = torch.zeros(h, w)
        for i in range(h):
            for j in range(w):
                feature = spatial_output[i, j]
                corr = F.cosine_similarity(
                    center_feature.unsqueeze(0), 
                    feature.unsqueeze(0), 
                    dim=0
                ).item()
                correlation_map[i, j] = corr
        
        im = axes[1, 2].imshow(correlation_map.numpy(), cmap='coolwarm', vmin=-1, vmax=1)
        axes[1, 2].set_title('Spatial Correlation')
        axes[1, 2].axis('off')
        plt.colorbar(im, ax=axes[1, 2])
    
    plt.tight_layout()
    
    # 保存图像
    safe_layer_name = layer_name.replace('.', '_').replace('/', '_')
    save_path = output_dir / f"{safe_layer_name}_spatial_patterns.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ 保存空间模式: {save_path}")


def detect_spatial_repetition(spatial_output):
    """检测空间重复模式"""
    
    h, w, d = spatial_output.shape
    
    # 计算局部区域之间的相似性
    patch_size = 8
    similarities = []
    
    for i in range(0, h - patch_size, patch_size // 2):
        for j in range(0, w - patch_size, patch_size // 2):
            patch1 = spatial_output[i:i+patch_size, j:j+patch_size].flatten()
            
            # 与其他区域比较
            for ii in range(i + patch_size, h - patch_size, patch_size):
                for jj in range(0, w - patch_size, patch_size):
                    patch2 = spatial_output[ii:ii+patch_size, jj:jj+patch_size].flatten()
                    
                    sim = F.cosine_similarity(
                        patch1.unsqueeze(0), 
                        patch2.unsqueeze(0), 
                        dim=1
                    ).item()
                    similarities.append(sim)
    
    if similarities:
        repetition_score = np.mean([s for s in similarities if s > 0.8])  # 高相似性的比例
        return repetition_score
    else:
        return 0.0


def compare_layer_outputs(attention_weights, output_dir):
    """比较不同层输出的相似性"""
    
    print("🔀 比较层间相似性...")
    
    layer_names = list(attention_weights.keys())
    if len(layer_names) < 2:
        return
    
    # 计算层间相似性矩阵
    similarity_matrix = np.zeros((len(layer_names), len(layer_names)))
    
    for i, name1 in enumerate(layer_names):
        for j, name2 in enumerate(layer_names):
            if i <= j:
                output1 = attention_weights[name1][0].flatten()  # 第一个batch
                output2 = attention_weights[name2][0].flatten()
                
                # 确保维度匹配
                min_len = min(len(output1), len(output2))
                output1 = output1[:min_len]
                output2 = output2[:min_len]
                
                sim = F.cosine_similarity(
                    output1.unsqueeze(0), 
                    output2.unsqueeze(0), 
                    dim=1
                ).item()
                
                similarity_matrix[i, j] = sim
                similarity_matrix[j, i] = sim
    
    # 可视化相似性矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        similarity_matrix, 
        annot=True, 
        fmt='.3f', 
        cmap='coolwarm',
        xticklabels=[name.split('.')[-2] for name in layer_names],
        yticklabels=[name.split('.')[-2] for name in layer_names]
    )
    plt.title('Layer Output Similarity Matrix')
    plt.tight_layout()
    
    save_path = output_dir / "layer_similarity_matrix.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ 保存相似性矩阵: {save_path}")


def analyze_attention_patterns():
    """主函数：使用真实图片分析attention模式"""
    analyze_real_image_attention()


if __name__ == "__main__":
    try:
        analyze_attention_patterns()
    except Exception as e:
        print(f"❌ 分析失败: {e}")
        import traceback
        traceback.print_exc()
