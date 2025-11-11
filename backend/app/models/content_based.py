"""
Content-based recommendation using TF-IDF and cosine similarity
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple
import pickle
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContentBasedRecommender:
    """
    Content-based filtering using course descriptions and metadata

    Uses TF-IDF vectorization and cosine similarity to find similar courses
    """

    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        self.tfidf_matrix = None
        self.course_indices = None
        self.courses_df = None
        self.similarity_matrix = None

    def fit(self, courses_df: pd.DataFrame):
        """
        Fit the content-based model

        Args:
            courses_df: DataFrame with 'course_id' and 'combined_text' columns
        """
        self.courses_df = courses_df.copy()

        # Create TF-IDF matrix
        logger.info("Creating TF-IDF matrix...")
        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.courses_df['combined_text']
        )

        # Create course ID to index mapping
        self.course_indices = pd.Series(
            self.courses_df.index,
            index=self.courses_df['course_id']
        ).to_dict()

        # Compute similarity matrix (memory intensive for large datasets)
        logger.info("Computing cosine similarity matrix...")
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)

        logger.info(f"Content-based model fitted with {len(self.courses_df)} courses")

    def get_similar_courses(self, course_id: int, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        Get most similar courses to a given course

        Args:
            course_id: ID of the course
            top_k: Number of similar courses to return

        Returns:
            List of (course_id, similarity_score) tuples
        """
        if course_id not in self.course_indices:
            logger.warning(f"Course {course_id} not found")
            return []

        idx = self.course_indices[course_id]
        similarity_scores = list(enumerate(self.similarity_matrix[idx]))

        # Sort by similarity (excluding the course itself)
        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )[1:top_k + 1]

        # Convert indices back to course IDs
        similar_courses = [
            (int(self.courses_df.iloc[i]['course_id']), score)
            for i, score in similarity_scores
        ]

        return similar_courses

    def recommend_for_user(self, user_ratings: pd.DataFrame, top_k: int = 10,
                          min_rating: float = 4.0) -> List[Tuple[int, float]]:
        """
        Recommend courses based on user's highly-rated courses

        Args:
            user_ratings: DataFrame with 'course_id' and 'rating' columns
            top_k: Number of recommendations to return
            min_rating: Minimum rating to consider a course as "liked"

        Returns:
            List of (course_id, score) tuples
        """
        # Get courses the user liked
        liked_courses = user_ratings[user_ratings['rating'] >= min_rating]['course_id'].values

        if len(liked_courses) == 0:
            logger.info("No highly-rated courses found, using random popular courses")
            return self._get_popular_courses(top_k)

        # Find similar courses for each liked course
        recommendations = {}

        for course_id in liked_courses:
            similar = self.get_similar_courses(course_id, top_k=top_k * 2)
            for sim_course_id, score in similar:
                # Skip if user already rated this course
                if sim_course_id in user_ratings['course_id'].values:
                    continue

                # Aggregate scores (simple average)
                if sim_course_id in recommendations:
                    recommendations[sim_course_id].append(score)
                else:
                    recommendations[sim_course_id] = [score]

        # Average the scores
        final_recommendations = [
            (course_id, np.mean(scores))
            for course_id, scores in recommendations.items()
        ]

        # Sort and return top K
        final_recommendations = sorted(
            final_recommendations,
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        return final_recommendations

    def _get_popular_courses(self, top_k: int = 10) -> List[Tuple[int, float]]:
        """Get popular courses as fallback"""
        if 'subscribers' in self.courses_df.columns:
            popular = self.courses_df.nlargest(top_k, 'subscribers')
        else:
            popular = self.courses_df.head(top_k)

        return [(int(row['course_id']), 0.5) for _, row in popular.iterrows()]

    def save(self, filepath: Path):
        """Save the model to disk"""
        model_data = {
            'vectorizer': self.vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'course_indices': self.course_indices,
            'courses_df': self.courses_df,
            'similarity_matrix': self.similarity_matrix,
            'max_features': self.max_features
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        logger.info(f"Model saved to {filepath}")

    def load(self, filepath: Path):
        """Load the model from disk"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.vectorizer = model_data['vectorizer']
        self.tfidf_matrix = model_data['tfidf_matrix']
        self.course_indices = model_data['course_indices']
        self.courses_df = model_data['courses_df']
        self.similarity_matrix = model_data['similarity_matrix']
        self.max_features = model_data['max_features']

        logger.info(f"Model loaded from {filepath}")
