from api.utils.constants import OUTPUT_DIR, MODEL_PATH
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from api.pipelines.flux_pipeline import FluxPipelineWrapper
import os
from PIL import Image
import uuid

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:5500"] if you want to restrict
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure the output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize the Flux model pipeline
model_path = MODEL_PATH
pipeline = FluxPipelineWrapper(model_path=model_path)

class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    seed: int | None = None
    width: int = 512
    height: int = 512

class GenerateResponse(BaseModel):
    image_path: str
    metadata: dict

@app.post("/generate", response_model=GenerateResponse)
async def generate_image(request: GenerateRequest):
    try:
        # Generate the image using the pipeline
        image = pipeline.generate_image(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            seed=request.seed,
            width=request.width,
            height=request.height
        )

        # Save the generated image
        unique_filename = f"{uuid.uuid4()}.png"
        image_path = os.path.join(OUTPUT_DIR, unique_filename)
        # Image.fromarray(image).save(image_path)
        image.save(image_path)

        # Prepare metadata
        metadata = {
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "seed": request.seed,
            "width": request.width,
            "height": request.height
        }

        return GenerateResponse(image_path=image_path, metadata=metadata)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))