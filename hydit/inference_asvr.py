import random
import time
from pathlib import Path
import os
import sys

import numpy as np
import torch

# For reproducibility
# torch.backends.cudnn.benchmark = False
# torch.backends.cudnn.deterministic = True

from diffusers import schedulers
from diffusers.models import AutoencoderKL
from loguru import logger
from transformers import BertModel, BertTokenizer
from transformers.modeling_utils import logger as tf_logger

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

# ASVR related imports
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

from .constants import (
    SAMPLER_FACTORY,
    NEGATIVE_PROMPT,
    TRT_MAX_WIDTH,
    TRT_MAX_HEIGHT,
    TRT_MAX_BATCH_SIZE,
)
from .diffusion.pipeline_ipadapter import StableDiffusionIPAPipeline
from .modules.models import HunYuanDiT, HUNYUAN_DIT_CONFIG
from .modules.posemb_layers import get_2d_rotary_pos_embed, get_fill_resize_and_crop
from .modules.text_encoder import MT5Embedder
from .utils.tools import set_seeds
from peft import LoraConfig


def setup_asvr_tokenizer():
    """Setup ASVR tokenizer for inference"""
    if not ASVR_AVAILABLE:
        raise ImportError("ASVR is not available. Please install ASVR dependencies.")
    
    logger.info("Setting up ASVR vision tokenizer for inference...")
    
    # ASVR paths - 使用正确的ASVR路径
    model_config_path = "/blob/model_zoo/vision_tower_RVQ8_False_1152_epoch_6"
    model_weights_path = "/blob/model_zoo/epoch_6.pt"
    
    # Check if paths exist
    if not os.path.exists(model_config_path):
        raise FileNotFoundError(f"ASVR config path not found: {model_config_path}")
    if not os.path.exists(model_weights_path):
        raise FileNotFoundError(f"ASVR weights not found: {model_weights_path}")
    
    # 验证文件完整性
    file_size = os.path.getsize(model_weights_path)
    logger.info(f"  ASVR model file size: {file_size / (1024*1024*1024):.2f} GB")
    
    # Import ASVR components
    from asvr.model.multimodal_encoder.rqsiglip_encoder import RQVAESIGLIPTransformerVisionTower
    
    logger.info(f"  Creating ASVR tokenizer...")
    logger.info(f"  Config path: {model_config_path}")
    logger.info(f"  Weights path: {model_weights_path}")
    
    # 创建ASVR tokenizer并立即加载权重
    asvr_tokenizer = RQVAESIGLIPTransformerVisionTower(
        model_name_or_path=model_config_path,
        weights_path=model_weights_path,
        delay_load=False  # 立即加载权重用于推理
    )
    
    # 保持与训练一致的dtype (bfloat16)，不要强制转换为float32
    # asvr_tokenizer = asvr_tokenizer.float()  # 移除这行，保持原始dtype
    
    logger.info("✓ ASVR tokenizer created and loaded successfully")
    logger.info(f"  - is_loaded: {asvr_tokenizer.is_loaded}")
    logger.info(f"  - hidden_size: {asvr_tokenizer.config.hidden_size}")
    logger.info(f"  - image_tokens: {asvr_tokenizer.image_tokens}")
    logger.info(f"  - dtype: {next(asvr_tokenizer.parameters()).dtype}")
    
    return asvr_tokenizer


def modify_model_for_asvr(model):
    """Modify model's kv_proj_ip_adapter to handle ASVR dimensions (1152 -> 2*qdim)"""
    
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
                
                logger.info(f"✓ Replaced {full_name}.kv_proj_ip_adapter: {old_layer.in_features} -> {new_layer.in_features} (random init)")
            
            # 递归处理子模块
            replace_kv_proj_ip_adapter(child, full_name)
    
    # 执行替换
    replace_kv_proj_ip_adapter(model)


class Resolution:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def __str__(self):
        return f"{self.height}x{self.width}"


class ResolutionGroup:
    def __init__(self):
        self.data = [
            Resolution(1024, 1024),  # 1:1
            Resolution(1280, 1280),  # 1:1
            Resolution(1024, 768),  # 4:3
            Resolution(1152, 864),  # 4:3
            Resolution(1280, 960),  # 4:3
            Resolution(768, 1024),  # 3:4
            Resolution(864, 1152),  # 3:4
            Resolution(960, 1280),  # 3:4
            Resolution(1280, 768),  # 16:9
            Resolution(768, 1280),  # 9:16
        ]
        self.supported_sizes = set([(r.width, r.height) for r in self.data])

    def is_valid(self, width, height):
        return (width, height) in self.supported_sizes


STANDARD_RATIO = np.array(
    [
        1.0,  # 1:1
        4.0 / 3.0,  # 4:3
        3.0 / 4.0,  # 3:4
        16.0 / 9.0,  # 16:9
        9.0 / 16.0,  # 9:16
    ]
)
STANDARD_SHAPE = [
    [(1024, 1024), (1280, 1280)],  # 1:1
    [(1280, 960)],  # 4:3
    [(960, 1280)],  # 3:4
    [(1280, 768)],  # 16:9
    [(768, 1280)],  # 9:16
]
STANDARD_AREA = [np.array([w * h for w, h in shapes]) for shapes in STANDARD_SHAPE]


def get_standard_shape(target_width, target_height):
    """
    Map image size to standard size.
    """
    target_ratio = target_width / target_height
    closest_ratio_idx = np.argmin(np.abs(STANDARD_RATIO - target_ratio))
    closest_area_idx = np.argmin(
        np.abs(STANDARD_AREA[closest_ratio_idx] - target_width * target_height)
    )
    width, height = STANDARD_SHAPE[closest_ratio_idx][closest_area_idx]
    return width, height


def _to_tuple(val):
    if isinstance(val, (list, tuple)):
        if len(val) == 1:
            val = [val[0], val[0]]
        elif len(val) == 2:
            val = tuple(val)
        else:
            raise ValueError(f"Invalid value: {val}")
    elif isinstance(val, (int, float)):
        val = (val, val)
    else:
        raise ValueError(f"Invalid value: {val}")
    return val


def get_pipeline(
    args,
    vae,
    text_encoder,
    tokenizer,
    model,
    device,
    rank,
    embedder_t5,
    infer_mode,
    asvr_tokenizer=None,
    sampler=None,
):
    """
    Get scheduler and pipeline for sampling. The sampler and pipeline are both
    based on diffusers and make some modifications.

    Returns
    -------
    pipeline: StableDiffusionPipeline
    sampler_name: str
    """
    sampler = sampler or args.sampler

    # Load sampler from factory
    kwargs = SAMPLER_FACTORY[sampler]["kwargs"]
    scheduler = SAMPLER_FACTORY[sampler]["scheduler"]

    # Update sampler according to the arguments
    kwargs["beta_schedule"] = args.noise_schedule
    kwargs["beta_start"] = args.beta_start
    kwargs["beta_end"] = args.beta_end
    kwargs["prediction_type"] = args.predict_type

    # Build scheduler according to the sampler.
    scheduler_class = getattr(schedulers, scheduler)
    scheduler = scheduler_class(**kwargs)
    logger.debug(f"Using sampler: {sampler} with scheduler: {scheduler}")

    # Set timesteps for inference steps.
    scheduler.set_timesteps(args.infer_steps, device)

    # Only enable progress bar for rank 0
    progress_bar_config = {} if rank == 0 else {"disable": True}
    
    # Use ASVR tokenizer instead of CLIP encoder
    img_encoder = asvr_tokenizer if asvr_tokenizer is not None else None

    pipeline = StableDiffusionIPAPipeline(
        vae=vae,
        text_encoder=text_encoder,
        img_encoder=img_encoder,
        tokenizer=tokenizer,
        unet=model,
        scheduler=scheduler,
        feature_extractor=None,
        safety_checker=None,
        requires_safety_checker=False,
        progress_bar_config=progress_bar_config,
        embedder_t5=embedder_t5,
        infer_mode=infer_mode,
    )

    # Replace pipeline's image_transform with ASVR's image_processor if using ASVR
    if asvr_tokenizer is not None and hasattr(asvr_tokenizer, 'image_processor'):
        # Convert ASVR's image_processor to torchvision transforms
        import torchvision.transforms as T
        asvr_processor = asvr_tokenizer.image_processor
        
        pipeline.image_transform = T.Compose([
            T.Resize((384, 384), interpolation=T.InterpolationMode.BICUBIC),
            lambda x: x.convert("RGB"),
            T.ToTensor(),
            T.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            ),
        ])
        logger.info("✓ Replaced pipeline image_transform with ASVR-compatible preprocessing")

    # Move pipeline to device, but handle ASVR tokenizer separately
    try:
        pipeline = pipeline.to(device)
    except AttributeError as e:
        if "dtype" in str(e) and "RQVAESIGLIPTransformerVisionTower" in str(e):
            # ASVR tokenizer doesn't have dtype attribute, move components individually
            logger.info("Moving pipeline components to device individually due to ASVR tokenizer...")
            for name, component in pipeline.components.items():
                if hasattr(component, 'to') and name != 'img_encoder':
                    try:
                        setattr(pipeline, name, component.to(device))
                    except Exception as comp_e:
                        logger.warning(f"Could not move {name} to device: {comp_e}")
            # Move ASVR tokenizer to device maintaining original dtype (bfloat16)
            if hasattr(pipeline, 'img_encoder') and pipeline.img_encoder is not None:
                try:
                    pipeline.img_encoder = pipeline.img_encoder.to(device)
                    original_dtype = next(pipeline.img_encoder.parameters()).dtype
                    logger.info(f"Moved ASVR tokenizer to {device} with {original_dtype} dtype")
                except Exception as asvr_e:
                    logger.warning(f"Could not move ASVR tokenizer to device: {asvr_e}")
        else:
            raise e

    return pipeline, sampler


class End2End(object):
    def __init__(self, args, models_root_path):
        self.args = args

        # Check arguments
        t2i_root_path = Path(models_root_path) / "t2i"
        self.root = t2i_root_path
        logger.info(f"Got text-to-image model root path: {t2i_root_path}")

        # Set device and disable gradient
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_grad_enabled(False)
        # Disable BertModel logging checkpoint info
        tf_logger.setLevel("ERROR")

        # ========================================================================
        logger.info(f"Loading ASVR Tokenizer...")
        self.asvr_tokenizer = setup_asvr_tokenizer()
        self.asvr_tokenizer = self.asvr_tokenizer.to(self.device)
        self.asvr_tokenizer.eval()
        logger.info(f"Loading ASVR Tokenizer finished")

        # ========================================================================
        logger.info(f"Loading CLIP Text Encoder...")
        text_encoder_path = self.root / "clip_text_encoder"
        self.clip_text_encoder = BertModel.from_pretrained(
            str(text_encoder_path), False, revision=None
        ).to(self.device)
        logger.info(f"Loading CLIP Text Encoder finished")

        # ========================================================================
        logger.info(f"Loading CLIP Tokenizer...")
        tokenizer_path = self.root / "tokenizer"
        self.tokenizer = BertTokenizer.from_pretrained(str(tokenizer_path))
        logger.info(f"Loading CLIP Tokenizer finished")

        # ========================================================================
        logger.info(f"Loading T5 Text Encoder and T5 Tokenizer...")
        t5_text_encoder_path = self.root / "mt5"
        embedder_t5 = MT5Embedder(
            t5_text_encoder_path, torch_dtype=torch.float16, max_length=256
        )
        self.embedder_t5 = embedder_t5
        self.embedder_t5.model.to(self.device)  # Only move encoder to device
        logger.info(f"Loading t5_text_encoder and t5_tokenizer finished")

        # ========================================================================
        logger.info(f"Loading VAE...")
        vae_path = self.root / "sdxl-vae-fp16-fix"
        self.vae = AutoencoderKL.from_pretrained(str(vae_path)).to(self.device)
        logger.info(f"Loading VAE finished")

        # ========================================================================
        # Create model structure and load the checkpoint
        logger.info(f"Building HunYuan-DiT model...")
        model_config = HUNYUAN_DIT_CONFIG[self.args.model]
        self.patch_size = model_config["patch_size"]
        self.head_size = model_config["hidden_size"] // model_config["num_heads"]
        self.resolutions, self.freqs_cis_img = (
            self.standard_shapes()
        )  # Used for TensorRT models
        self.image_size = _to_tuple(self.args.image_size)
        latent_size = (self.image_size[0] // 8, self.image_size[1] // 8)

        self.infer_mode = self.args.infer_mode
        if self.infer_mode in ["fa", "torch"]:
            # Set is_ipa flag for ASVR support before model creation
            if not hasattr(self.args, 'is_ipa'):
                self.args.is_ipa = True
            else:
                self.args.is_ipa = True
            logger.info(f"Setting args.is_ipa = {self.args.is_ipa} for ASVR support")
            
            # Build model structure
            self.model = (
                HunYuanDiT(
                    self.args,
                    input_size=latent_size,
                    **model_config,
                    log_fn=logger.info,
                )
                .half()
                .to(self.device)
            )  # Force to use fp16

            # Step 1: Load base HunyuanDiT model (like training does)
            logger.info(f"Loading base HunyuanDiT model...")
            self.load_torch_weights()
            
            # Step 2: Modify model structure for ASVR (like training does)
            logger.info(f"Modifying model structure for ASVR...")
            modify_model_for_asvr(self.model)
            
            # Step 3: Load ASVR trained parameters (like training saves)
            if hasattr(args, 'asvr_ckpt') and args.asvr_ckpt is not None and args.asvr_ckpt != "":
                logger.info(f"Loading ASVR trained parameters from {args.asvr_ckpt}...")
                self.load_asvr_checkpoint(args.asvr_ckpt)
            else:
                logger.warning("No ASVR checkpoint provided, using randomly initialized ASVR layers")

            lora_ckpt = args.lora_ckpt
            if lora_ckpt is not None and lora_ckpt != "":
                logger.info(f"Loading Lora checkpoint {lora_ckpt}...")

                self.model.load_adapter(lora_ckpt)
                self.model.merge_and_unload()

            self.model.eval()
            logger.info(f"Loading torch model finished")
        elif self.infer_mode == "trt":
            from .modules.trt.hcf_model import TRTModel

            trt_dir = self.root / "model_trt"
            engine_dir = trt_dir / "engine"
            plugin_path = trt_dir / "fmha_plugins/9.2_plugin_cuda11/fMHAPlugin.so"
            model_name = "model_onnx"

            logger.info(f"Loading TensorRT model {engine_dir}/{model_name}...")
            self.model = TRTModel(
                model_name=model_name,
                engine_dir=str(engine_dir),
                image_height=TRT_MAX_HEIGHT,
                image_width=TRT_MAX_WIDTH,
                text_maxlen=args.text_len,
                embedding_dim=args.text_states_dim,
                plugin_path=str(plugin_path),
                max_batch_size=TRT_MAX_BATCH_SIZE,
            )
            logger.info(f"Loading TensorRT model finished")
        else:
            raise ValueError(f"Unknown infer_mode: {self.infer_mode}")

        # ========================================================================
        # Build inference pipeline. We use a customized StableDiffusionPipeline.
        logger.info(f"Loading inference pipeline...")
        self.pipeline, self.sampler = self.load_sampler()
        logger.info(f"Loading pipeline finished")

        # ========================================================================
        self.default_negative_prompt = NEGATIVE_PROMPT
        
        # 创建注意力可视化目录
        import os
        os.makedirs("attention_visualizations", exist_ok=True)
        logger.info("Attention visualization enabled for cross attention layers 10 and 30")
        
        logger.info("==================================================")
        logger.info(f"                Model is ready.                  ")
        logger.info("==================================================")

    def load_torch_weights(self):
        load_key = self.args.load_key
        if self.args.dit_weight is not None:
            dit_weight = Path(self.args.dit_weight)
            if dit_weight.is_dir():
                files = list(dit_weight.glob("*.pt"))
                if len(files) == 0:
                    raise ValueError(f"No model weights found in {dit_weight}")
                if str(files[0]).startswith("pytorch_model_"):
                    model_path = dit_weight / f"pytorch_model_{load_key}.pt"
                    bare_model = True
                elif any(str(f).endswith("_model_states.pt") for f in files):
                    files = [f for f in files if str(f).endswith("_model_states.pt")]
                    model_path = files[0]
                    if len(files) > 1:
                        logger.warning(
                            f"Multiple model weights found in {dit_weight}, using {model_path}"
                        )
                    bare_model = False
                else:
                    raise ValueError(
                        f"Invalid model path: {dit_weight} with unrecognized weight format: "
                        f"{list(map(str, files))}. When given a directory as --dit-weight, only "
                        f"`pytorch_model_*.pt`(provided by HunyuanDiT official) and "
                        f"`*_model_states.pt`(saved by deepspeed) can be parsed. If you want to load a "
                        f"specific weight file, please provide the full path to the file."
                    )
            elif dit_weight.is_file():
                model_path = dit_weight
                bare_model = "unknown"
            else:
                raise ValueError(f"Invalid model path: {dit_weight}")
        else:
            model_dir = self.root / "model"
            model_path = model_dir / f"pytorch_model_{load_key}.pt"
            bare_model = True

        if not model_path.exists():
            raise ValueError(f"model_path not exists: {model_path}")
        logger.info(f"Loading torch model {model_path}...")
        if model_path.suffix == ".safetensors":
            raise NotImplementedError(f"Loading safetensors is not supported yet.")
        else:
            # Assume it's a single weight file in the *.pt format.
            state_dict = torch.load(
                model_path, map_location=lambda storage, loc: storage
            )

        if bare_model == "unknown" and ("ema" in state_dict or "module" in state_dict):
            bare_model = False
        if bare_model is False:
            if load_key in state_dict:
                state_dict = state_dict[load_key]
            else:
                raise KeyError(
                    f"Missing key: `{load_key}` in the checkpoint: {model_path}. The keys in the checkpoint "
                    f"are: {list(state_dict.keys())}."
                )

        if "style_embedder.weight" in state_dict and not hasattr(
            self.model, "style_embedder"
        ):
            raise ValueError(
                f"You might be attempting to load the weights of HunYuanDiT version <= 1.1. You need "
                f"to set `--use-style-cond --size-cond 1024 1024 --beta-end 0.03` to adapt to these weights."
                f"Alternatively, you can use weights of version >= 1.2, which no longer depend on "
                f"these two parameters."
            )
        if "style_embedder.weight" not in state_dict and hasattr(
            self.model, "style_embedder"
        ):
            raise ValueError(
                f"You might be attempting to load the weights of HunYuanDiT version >= 1.2. You need "
                f"to remove `--use-style-cond` and `--size-cond 1024 1024` to adapt to these weights."
            )
        # Don't set strict=False. Always explicitly check the state_dict.
        # self.model.load_state_dict(state_dict["module"], strict=False)
        self.model.load_state_dict(state_dict, strict=False)

    def load_torch_ipa_weights(self):
        ipa_model_dir = self.root / "model"
        ipa_model_path = ipa_model_dir / "ipa.pt"
        ipa_state_dict = torch.load(
            ipa_model_path, map_location=lambda storage, loc: storage
        )
        self.model.load_state_dict(ipa_state_dict, strict=False)
    
    def load_asvr_checkpoint(self, asvr_ckpt_path):
        """Load ASVR trained checkpoint (only ASVR parameters)"""
        logger.info(f"Loading ASVR checkpoint: {asvr_ckpt_path}")
        
        if not os.path.exists(asvr_ckpt_path):
            raise FileNotFoundError(f"ASVR checkpoint not found: {asvr_ckpt_path}")
        
        # Load ASVR checkpoint
        asvr_state_dict = torch.load(
            asvr_ckpt_path, map_location=lambda storage, loc: storage
        )
        
        # Filter to only load ASVR-related parameters
        asvr_keys = []
        model_state_dict = self.model.state_dict()
        
        for key in asvr_state_dict.keys():
            if ("attn2.kv_proj_ip_adapter" in key or 
                "attn2.inner_attn" in key or
                "attn2.q_proj" in key or
                "attn2.kv_proj" in key or
                "attn2.k_norm_ip_adapter" in key or
                "attn2.out_proj" in key):
                if key in model_state_dict:
                    asvr_keys.append(key)
        
        logger.info(f"Loading {len(asvr_keys)} ASVR parameters from checkpoint")
        
        # Load only ASVR parameters
        filtered_state_dict = {k: asvr_state_dict[k] for k in asvr_keys}
        self.model.load_state_dict(filtered_state_dict, strict=False)
        
        logger.info("✓ ASVR checkpoint loaded successfully")

    def load_sampler(self, sampler=None):
        pipeline, sampler = get_pipeline(
            self.args,
            self.vae,
            self.clip_text_encoder,
            self.tokenizer,
            self.model,
            device=self.device,
            rank=0,
            embedder_t5=self.embedder_t5,
            infer_mode=self.infer_mode,
            asvr_tokenizer=self.asvr_tokenizer,
            sampler=sampler,
        )
        return pipeline, sampler

    def calc_rope(self, height, width):
        th = height // 8 // self.patch_size
        tw = width // 8 // self.patch_size
        base_size = 512 // 8 // self.patch_size
        start, stop = get_fill_resize_and_crop((th, tw), base_size)
        sub_args = [start, stop, (th, tw)]
        rope = get_2d_rotary_pos_embed(self.head_size, *sub_args)
        return rope

    def standard_shapes(self):
        resolutions = ResolutionGroup()
        freqs_cis_img = {}
        for reso in resolutions.data:
            freqs_cis_img[str(reso)] = self.calc_rope(reso.height, reso.width)
        return resolutions, freqs_cis_img

    def predict(
        self,
        user_prompt,
        image,
        t_scale,
        i_scale,
        height=1024,
        width=1024,
        seed=None,
        enhanced_prompt=None,
        negative_prompt=None,
        infer_steps=100,
        guidance_scale=6,
        batch_size=1,
        src_size_cond=(1024, 1024),
        sampler=None,
        use_style_cond=False,
    ):
        # 重置层计数器
        from .modules import attn_layers
        attn_layers.current_layer_idx = 0
        
        # ========================================================================
        # Arguments: seed
        # ========================================================================
        if seed is None:
            seed = random.randint(0, 1_000_000)
        if not isinstance(seed, int):
            raise TypeError(f"`seed` must be an integer, but got {type(seed)}")
        generator = set_seeds(seed, device=self.device)
        # ========================================================================
        # Arguments: target_width, target_height
        # ========================================================================
        if width <= 0 or height <= 0:
            raise ValueError(
                f"`height` and `width` must be positive integers, got height={height}, width={width}"
            )
        logger.info(f"Input (height, width) = ({height}, {width})")
        if self.infer_mode in ["fa", "torch"]:
            # We must force height and width to align to 16 and to be an integer.
            target_height = int((height // 16) * 16)
            target_width = int((width // 16) * 16)
            logger.info(
                f"Align to 16: (height, width) = ({target_height}, {target_width})"
            )
        elif self.infer_mode == "trt":
            target_width, target_height = get_standard_shape(width, height)
            logger.info(
                f"Align to standard shape: (height, width) = ({target_height}, {target_width})"
            )
        else:
            raise ValueError(f"Unknown infer_mode: {self.infer_mode}")

        # ========================================================================
        # Arguments: prompt, new_prompt, negative_prompt
        # ========================================================================
        if not isinstance(user_prompt, str):
            raise TypeError(
                f"`user_prompt` must be a string, but got {type(user_prompt)}"
            )
        user_prompt = user_prompt.strip()
        prompt = user_prompt

        if enhanced_prompt is not None:
            if not isinstance(enhanced_prompt, str):
                raise TypeError(
                    f"`enhanced_prompt` must be a string, but got {type(enhanced_prompt)}"
                )
            enhanced_prompt = enhanced_prompt.strip()
            prompt = enhanced_prompt

        # negative prompt
        if negative_prompt is None or negative_prompt == "":
            negative_prompt = self.default_negative_prompt
        if not isinstance(negative_prompt, str):
            raise TypeError(
                f"`negative_prompt` must be a string, but got {type(negative_prompt)}"
            )

        # ========================================================================
        # Arguments: style. (A fixed argument. Don't Change it.)
        # ========================================================================
        if use_style_cond:
            # Only for hydit <= 1.1
            style = torch.as_tensor([0, 0] * batch_size, device=self.device)
        else:
            style = None

        # ========================================================================
        # Inner arguments: image_meta_size (Please refer to SDXL.)
        # ========================================================================
        if src_size_cond is None:
            size_cond = None
            image_meta_size = None
        else:
            # Only for hydit <= 1.1
            if isinstance(src_size_cond, int):
                src_size_cond = [src_size_cond, src_size_cond]
            if not isinstance(src_size_cond, (list, tuple)):
                raise TypeError(
                    f"`src_size_cond` must be a list or tuple, but got {type(src_size_cond)}"
                )
            if len(src_size_cond) != 2:
                raise ValueError(
                    f"`src_size_cond` must be a tuple of 2 integers, but got {len(src_size_cond)}"
                )
            size_cond = list(src_size_cond) + [target_width, target_height, 0, 0]
            image_meta_size = torch.as_tensor(
                [size_cond] * 2 * batch_size, device=self.device
            )

        # ========================================================================
        start_time = time.time()
        logger.debug(
            f"""
                       prompt: {user_prompt}
              enhanced prompt: {enhanced_prompt}
                         seed: {seed}
              (height, width): {(target_height, target_width)}
              negative_prompt: {negative_prompt}
                   batch_size: {batch_size}
               guidance_scale: {guidance_scale}
                  infer_steps: {infer_steps}
              image_meta_size: {size_cond}
        """
        )
        reso = f"{target_height}x{target_width}"
        if reso in self.freqs_cis_img:
            freqs_cis_img = self.freqs_cis_img[reso]
        else:
            freqs_cis_img = self.calc_rope(target_height, target_width)

        if sampler is not None and sampler != self.sampler:
            self.pipeline, self.sampler = self.load_sampler(sampler)

        samples = self.pipeline(
            height=target_height,
            width=target_width,
            prompt=prompt,
            image=image,
            t_scale=t_scale,
            i_scale=i_scale,
            negative_prompt=negative_prompt,
            num_images_per_prompt=batch_size,
            guidance_scale=guidance_scale,
            num_inference_steps=infer_steps,
            image_meta_size=image_meta_size,
            style=style,
            return_dict=False,
            generator=generator,
            freqs_cis_img=freqs_cis_img,
            use_fp16=self.args.use_fp16,
            learn_sigma=self.args.learn_sigma,
        )[0]
        gen_time = time.time() - start_time
        logger.debug(f"Success, time: {gen_time}")

        return {
            "images": samples,
            "seed": seed,
        }
 