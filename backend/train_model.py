"""
Script to train and evaluate the recommendation models
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from app.config import settings
from app.utils.data_loader import DataLoader
from app.utils.preprocessing import DataPreprocessor
from app.utils.metrics import RecommenderMetrics
from app.models.content_based import ContentBasedRecommender
from app.models.collaborative import CollaborativeRecommender
from app.models.hybrid import HybridRecommender

import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Train and evaluate recommendation models"""

    logger.info("=" * 80)
    logger.info("EduRecommender - Model Training and Evaluation")
    logger.info("=" * 80)

    # 1. Load Data
    logger.info("\n[1/6] Loading data...")
    data_loader = DataLoader(settings.DATA_DIR)
    courses_df, ratings_df = data_loader.load_udemy_data()

    logger.info(f"Loaded {len(courses_df)} courses")
    logger.info(f"Loaded {len(ratings_df)} ratings")

    # 2. Preprocess Data
    logger.info("\n[2/6] Preprocessing data...")
    preprocessor = DataPreprocessor(
        min_ratings_per_user=settings.MIN_RATINGS_PER_USER,
        min_ratings_per_course=settings.MIN_RATINGS_PER_COURSE
    )

    courses_df = preprocessor.clean_courses(courses_df)
    ratings_df = preprocessor.clean_ratings(ratings_df)

    logger.info(f"After cleaning: {len(courses_df)} courses, {len(ratings_df)} ratings")
    logger.info(f"Users: {ratings_df['user_id'].nunique()}")

    # 3. Train-Test Split
    logger.info("\n[3/6] Splitting train/test sets...")
    train_df, test_df = preprocessor.split_train_test(ratings_df, test_size=0.2)

    logger.info(f"Train set: {len(train_df)} ratings")
    logger.info(f"Test set: {len(test_df)} ratings")

    # 4. Train Models
    logger.info("\n[4/6] Training models...")

    # Content-Based Model
    logger.info("\nTraining Content-Based model...")
    content_model = ContentBasedRecommender(max_features=5000)
    content_model.fit(courses_df)

    # Collaborative Filtering - SVD
    logger.info("\nTraining Collaborative Filtering (SVD) model...")
    collab_model = CollaborativeRecommender(method='svd')
    collab_model.fit(train_df, courses_df)

    # Hybrid Model
    logger.info("\nTraining Hybrid model...")
    hybrid_model = HybridRecommender(
        content_weight=settings.CONTENT_WEIGHT,
        collaborative_weight=settings.COLLABORATIVE_WEIGHT
    )
    hybrid_model.fit(courses_df, train_df)

    # 5. Evaluate Models
    logger.info("\n[5/6] Evaluating models...")

    models = {
        'Hybrid': hybrid_model,
        'Collaborative (SVD)': collab_model,
        'Content-Based': content_model
    }

    comparison_df = RecommenderMetrics.compare_models(
        models, test_df, k_values=[5, 10, 20]
    )

    logger.info("\n" + "=" * 80)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 80)
    logger.info("\n" + comparison_df.to_string(index=False))

    # Save detailed results
    results_file = settings.PROCESSED_DATA_DIR / "evaluation_results.csv"
    comparison_df.to_csv(results_file, index=False)
    logger.info(f"\nResults saved to: {results_file}")

    # 6. Save Models
    logger.info("\n[6/6] Saving models...")
    model_dir = settings.PROCESSED_DATA_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    hybrid_model.save(model_dir)
    logger.info(f"Models saved to: {model_dir}")

    # Print summary statistics
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)

    best_k10 = comparison_df[comparison_df['k'] == 10].sort_values(
        'ndcg@k', ascending=False
    ).iloc[0]

    logger.info(f"\nBest Model (K=10): {best_k10['model']}")
    logger.info(f"  Precision@10: {best_k10['precision@k']:.4f}")
    logger.info(f"  Recall@10: {best_k10['recall@k']:.4f}")
    logger.info(f"  NDCG@10: {best_k10['ndcg@k']:.4f}")
    logger.info(f"  F1@10: {best_k10['f1@k']:.4f}")
    logger.info(f"  Coverage: {best_k10['coverage']:.2f}%")

    logger.info("\n" + "=" * 80)
    logger.info("Training and evaluation complete!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
