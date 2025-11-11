"""
Configuration settings for the recommendation system
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """Application settings"""

    # Project paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

    # API settings
    API_TITLE: str = "EduRecommender API"
    API_VERSION: str = "1.0.0"
    API_DESCRIPTION: str = "Hybrid recommendation system for online courses"

    # Model settings
    CONTENT_WEIGHT: float = 0.3
    COLLABORATIVE_WEIGHT: float = 0.7
    MIN_RATINGS_PER_USER: int = 5
    MIN_RATINGS_PER_COURSE: int = 3

    # Recommendation settings
    TOP_K: int = 10
    SIMILARITY_THRESHOLD: float = 0.1

    class Config:
        env_file = ".env"


settings = Settings()

# Create directories if they don't exist
settings.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
