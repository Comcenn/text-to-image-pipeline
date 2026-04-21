import torch
from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
from PIL import Image

class FluxPipelineWrapper:
    def __init__(self, model_path: str):
        if not torch.cuda.is_available():
            print("cuda is not available")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load the real Flux 1.0 pipeline
        self.pipe = FluxPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            use_safetensors=True
        ).to(self.device)

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        seed: int | None = None,
        width: int = 512,
        height: int = 512,
    ) -> Image.Image:

        # Seed handling
        generator = None
        if seed is not None:
            generator = torch.Generator(self.device).manual_seed(seed)

        # Run inference
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            generator=generator,
        )

        # Diffusers returns a list of PIL images
        return result.images[0]
