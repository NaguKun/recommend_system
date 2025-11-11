"""
FastAPI application for EduRecommender
"""
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging
import sys

from .config import settings
from .api import routes
from .utils.data_loader import DataLoader
from .utils.preprocessing import DataPreprocessor
from .models.hybrid import HybridRecommender

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('app.log')
    ]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=settings.API_DESCRIPTION
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(routes.router)

# Setup templates and static files
BASE_DIR = Path(__file__).resolve().parent.parent.parent
templates_dir = BASE_DIR / "frontend" / "templates"
static_dir = BASE_DIR / "frontend" / "static"

# Create directories if they don't exist
templates_dir.mkdir(parents=True, exist_ok=True)
static_dir.mkdir(parents=True, exist_ok=True)

templates = Jinja2Templates(directory=str(templates_dir))

# Mount static files
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Global recommender instance
recommender = None


@app.on_event("startup")
async def startup_event():
    """Initialize the recommendation system on startup"""
    global recommender

    try:
        logger.info("Starting EduRecommender system...")

        # Load data
        logger.info("Loading data...")
        data_loader = DataLoader(settings.DATA_DIR)
        courses_df, ratings_df = data_loader.load_udemy_data()

        # Preprocess data
        logger.info("Preprocessing data...")
        preprocessor = DataPreprocessor(
            min_ratings_per_user=settings.MIN_RATINGS_PER_USER,
            min_ratings_per_course=settings.MIN_RATINGS_PER_COURSE
        )

        courses_df = preprocessor.clean_courses(courses_df)
        ratings_df = preprocessor.clean_ratings(ratings_df)

        # Initialize and fit hybrid recommender
        logger.info("Initializing hybrid recommender...")
        recommender = HybridRecommender(
            content_weight=settings.CONTENT_WEIGHT,
            collaborative_weight=settings.COLLABORATIVE_WEIGHT
        )

        # Try to load pre-trained models
        model_dir = settings.PROCESSED_DATA_DIR / "models"
        if (model_dir / "hybrid_metadata.pkl").exists():
            logger.info("Loading pre-trained models...")
            recommender.load(model_dir)
        else:
            logger.info("Training new models...")
            recommender.fit(courses_df, ratings_df)

            # Save models
            model_dir.mkdir(parents=True, exist_ok=True)
            recommender.save(model_dir)

        # Set recommender in routes
        routes.set_recommender(recommender)

        logger.info("EduRecommender system ready!")
        logger.info(f"Total courses: {len(courses_df)}")
        logger.info(f"Total users: {ratings_df['user_id'].nunique()}")
        logger.info(f"Total ratings: {len(ratings_df)}")

    except Exception as e:
        logger.error(f"Error during startup: {e}", exc_info=True)
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down EduRecommender system...")


@app.get("/")
async def serve_home(request: Request):
    """Serve the main web UI"""
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "api_url": "/api"}
    )


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "recommender_status": "ready" if recommender and recommender.is_fitted else "not ready"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
