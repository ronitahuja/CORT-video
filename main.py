from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import dotenv
import os
import logging
import numpy as np
import uvicorn

from helpers import S3Helper
from helpers import MongoHelper
from helpers import QdrantHelper

from service import ImageProcessingService
from service import VideoProcessingService

np.float = float
dotenv.load_dotenv()

logger = logging.getLogger(__name__)

app = FastAPI(
    title="CORT Video Processing API",
    description="API for video and image processing with face recognition",
    version="1.0.0",
    docs_url="/docs" if os.getenv("ENV") == "dev" else None,
    redoc_url="/redoc" if os.getenv("ENV") == "dev" else None,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize helpers
mongo_helper = MongoHelper()
qdrant_helper = QdrantHelper()
s3_helper = S3Helper()

# Include routers
app.include_router(
    ImageProcessingService.create_router(mongo_helper, qdrant_helper, s3_helper),
    prefix="/api",
    tags=["Image Processing"]
)
app.include_router(
    VideoProcessingService.create_router(mongo_helper, qdrant_helper, s3_helper),
    prefix="/api",
    tags=["Video Processing"]
)


@app.get("/")
async def root():
    return {"message": "CORT Video Processing API is running", "status": "healthy"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    
    logger.info(f"Starting FastAPI server on {host}:{port}")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=False,  # Set to True for development
        log_level="info"
    )
