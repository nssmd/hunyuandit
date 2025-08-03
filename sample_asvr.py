from pathlib import Path

from loguru import logger

from hydit.config import get_args
from hydit.inference_asvr import End2End

from torchvision import transforms as T
import numpy as np

# 确保matplotlib可用
try:
    import matplotlib.pyplot as plt
    logger.info("✓ matplotlib is available for attention visualization")
except ImportError:
    logger.warning("❌ matplotlib not found. Please install with: pip install matplotlib")
    logger.warning("Attention visualization will be disabled.")

norm_transform = T.Compose(
    [
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ]
)

from PIL import Image


def inferencer():
    args = get_args()
    models_root_path = Path(args.model_root)
    if not models_root_path.exists():
        raise ValueError(f"`models_root` not exists: {models_root_path}")

    # Load models
    gen = End2End(args, models_root_path)

    # Try to enhance prompt
    if args.enhance:
        logger.info("Loading DialogGen model (for prompt enhancement)...")
        from mllm.dialoggen_demo import DialogGen
        enhancer = DialogGen(str(models_root_path / "dialoggen"), args.load_4bit)
        logger.info("DialogGen model loaded.")
    else:
        enhancer = None

    return args, gen, enhancer


if __name__ == "__main__":

    args, gen, enhancer = inferencer()

    if enhancer:
        logger.info("Prompt Enhancement...")
        success, enhanced_prompt = enhancer(args.prompt)
        if not success:
            logger.info("Sorry, the prompt is not compliant, refuse to draw.")
            exit()
        logger.info(f"Enhanced prompt: {enhanced_prompt}")
    else:
        enhanced_prompt = None
   
    # Run ASVR inference
    logger.info("Generating images with ASVR...")
    height, width = args.image_size

    # Load reference image for ASVR
    if hasattr(args, 'ref_image_path') and args.ref_image_path:
        ref_image = Image.open(args.ref_image_path).convert("RGB")
        logger.info(f"Loaded reference image: {args.ref_image_path}")
    else:
        logger.error("No reference image provided. Please use --ref-image-path to specify a reference image.")
        exit(1)

    # ASVR specific parameters
    i_scale = getattr(args, 'i_scale', 1.0)  # Image scale for ASVR influence
    t_scale = getattr(args, 't_scale', 1.0)  # Text scale

    logger.info(f"ASVR Parameters:")
    logger.info(f"  - Image scale (i_scale): {i_scale}")
    logger.info(f"  - Text scale (t_scale): {t_scale}")
    logger.info(f"  - Reference image size: {ref_image.size}")

    results = gen.predict(
        args.prompt,
        height=height,
        width=width,
        image=ref_image,
        i_scale=i_scale,
        t_scale=t_scale,
        seed=getattr(args, 'seed', 3333),
        enhanced_prompt=enhanced_prompt,
        negative_prompt=getattr(args, 'negative', None),
        infer_steps=args.infer_steps,
        guidance_scale=getattr(args, 'guidance_scale', 6.0),
        batch_size=args.batch_size,
        src_size_cond=getattr(args, 'size_cond', [1024, 1024]),
    )
    images = results["images"]

    # Save results
    save_dir = Path("results_asvr")
    save_dir.mkdir(exist_ok=True)
    
    # Find the first available index
    all_files = list(save_dir.glob("*.png"))
    if all_files:
        start = max([int(f.stem) for f in all_files]) + 1
    else:
        start = 0

    for idx, pil_img in enumerate(images):
        save_path = save_dir / f"{idx + start}.png"
        pil_img.save(save_path)
        logger.info(f"Save to {save_path}")

    logger.info(f"ASVR inference completed! Generated {len(images)} image(s)")
    logger.info(f"Used seed: {results.get('seed', 'unknown')}")
    logger.info("ASVR (image-to-image) attention visualizations saved to 'attention_visualizations/' directory")
    logger.info("  - asvr_attention_layer_10.png")
    logger.info("  - asvr_attention_layer_30.png") 