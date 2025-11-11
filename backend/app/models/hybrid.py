"""
Hybrid recommendation system combining content-based and collaborative filtering
"""
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import pickle
import logging
from .content_based import ContentBasedRecommender
from .collaborative import CollaborativeRecommender

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRecommender:
    """
    Hybrid recommendation system combining:
    - Content-based filtering (TF-IDF + cosine similarity)
    - Collaborative filtering (SVD matrix factorization)

    Uses weighted combination with dynamic weighting based on user history
    """

    def __init__(self, content_weight: float = 0.3, collaborative_weight: float = 0.7):
        """
        Args:
            content_weight: Weight for content-based recommendations (0-1)
            collaborative_weight: Weight for collaborative filtering (0-1)
        """
        self.content_weight = content_weight
        self.collaborative_weight = collaborative_weight

        # Normalize weights
        total = content_weight + collaborative_weight
        self.content_weight /= total
        self.collaborative_weight /= total

        self.content_model = ContentBasedRecommender()
        self.collaborative_model = CollaborativeRecommender(method='svd')

        self.courses_df = None
        self.ratings_df = None
        self.is_fitted = False

    def fit(self, courses_df: pd.DataFrame, ratings_df: pd.DataFrame):
        """
        Fit both content-based and collaborative models

        Args:
            courses_df: DataFrame with course information
            ratings_df: DataFrame with user ratings
        """
        self.courses_df = courses_df.copy()
        self.ratings_df = ratings_df.copy()

        logger.info("Fitting content-based model...")
        self.content_model.fit(courses_df)

        logger.info("Fitting collaborative filtering model...")
        self.collaborative_model.fit(ratings_df, courses_df)

        self.is_fitted = True
        logger.info("Hybrid recommender fitted successfully")

    def recommend(self, user_id: int, top_k: int = 10,
                 exclude_rated: bool = True) -> List[Dict]:
        """
        Generate hybrid recommendations for a user

        Args:
            user_id: User ID
            top_k: Number of recommendations to return
            exclude_rated: Whether to exclude courses already rated by user

        Returns:
            List of recommendation dictionaries with course info and scores
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        # Get user's rating history
        user_ratings = self.ratings_df[self.ratings_df['user_id'] == user_id]

        # Determine dynamic weights based on user history
        content_w, collab_w = self._get_dynamic_weights(user_ratings)

        # Get recommendations from both models
        content_recs = self._get_content_recommendations(
            user_ratings, top_k * 3, exclude_rated
        )
        collab_recs = self._get_collaborative_recommendations(
            user_id, top_k * 3, exclude_rated
        )

        # Combine recommendations
        combined_scores = self._combine_scores(
            content_recs, collab_recs, content_w, collab_w
        )

        # Sort and get top K
        recommendations = sorted(
            combined_scores.items(),
            key=lambda x: x[1]['final_score'],
            reverse=True
        )[:top_k]

        # Add course details
        result = []
        for course_id, scores in recommendations:
            course_info = self._get_course_info(course_id)
            course_info.update({
                'final_score': round(scores['final_score'], 3),
                'content_score': round(scores['content_score'], 3),
                'collaborative_score': round(scores['collaborative_score'], 3)
            })
            result.append(course_info)

        return result

    def _get_dynamic_weights(self, user_ratings: pd.DataFrame) -> Tuple[float, float]:
        """
        Calculate dynamic weights based on user's rating history

        New users get more weight on content-based
        Active users get more weight on collaborative filtering
        """
        num_ratings = len(user_ratings)

        if num_ratings < 5:
            # New user: favor content-based
            content_w = 0.7
            collab_w = 0.3
        elif num_ratings < 15:
            # Moderate user: balanced
            content_w = 0.4
            collab_w = 0.6
        else:
            # Active user: favor collaborative
            content_w = self.content_weight
            collab_w = self.collaborative_weight

        return content_w, collab_w

    def _get_content_recommendations(self, user_ratings: pd.DataFrame,
                                    top_k: int, exclude_rated: bool) -> Dict[int, float]:
        """Get recommendations from content-based model"""
        content_recs = self.content_model.recommend_for_user(
            user_ratings, top_k=top_k
        )

        return {course_id: score for course_id, score in content_recs}

    def _get_collaborative_recommendations(self, user_id: int,
                                          top_k: int, exclude_rated: bool) -> Dict[int, float]:
        """Get recommendations from collaborative filtering model"""
        collab_recs = self.collaborative_model.recommend(
            user_id, top_k=top_k, exclude_rated=exclude_rated
        )

        # Normalize scores to 0-1 range
        if collab_recs:
            max_score = max(score for _, score in collab_recs)
            min_score = min(score for _, score in collab_recs)
            score_range = max_score - min_score if max_score > min_score else 1

            normalized = {
                course_id: (score - min_score) / score_range
                for course_id, score in collab_recs
            }
            return normalized

        return {}

    def _combine_scores(self, content_scores: Dict[int, float],
                       collab_scores: Dict[int, float],
                       content_weight: float,
                       collab_weight: float) -> Dict[int, Dict]:
        """
        Combine scores from both models using weighted average

        Args:
            content_scores: Scores from content-based model
            collab_scores: Scores from collaborative filtering
            content_weight: Weight for content-based scores
            collab_weight: Weight for collaborative scores

        Returns:
            Dictionary mapping course_id to score components
        """
        combined = {}

        # Get all unique course IDs
        all_courses = set(content_scores.keys()) | set(collab_scores.keys())

        for course_id in all_courses:
            content_score = content_scores.get(course_id, 0.0)
            collab_score = collab_scores.get(course_id, 0.0)

            # Calculate weighted score
            final_score = (
                content_weight * content_score +
                collab_weight * collab_score
            )

            combined[course_id] = {
                'content_score': content_score,
                'collaborative_score': collab_score,
                'final_score': final_score
            }

        return combined

    def _get_course_info(self, course_id: int) -> Dict:
        """Get course information"""
        course = self.courses_df[self.courses_df['course_id'] == course_id]

        if course.empty:
            return {'course_id': course_id, 'course_title': 'Unknown'}

        course_dict = course.iloc[0].to_dict()

        # Remove large text fields for response
        course_dict.pop('combined_text', None)
        course_dict.pop('description', None)

        return course_dict

    def get_similar_courses(self, course_id: int, top_k: int = 10) -> List[Dict]:
        """
        Get courses similar to a given course (content-based)

        Args:
            course_id: Course ID
            top_k: Number of similar courses

        Returns:
            List of similar course dictionaries
        """
        similar = self.content_model.get_similar_courses(course_id, top_k)

        result = []
        for sim_course_id, score in similar:
            course_info = self._get_course_info(sim_course_id)
            course_info['similarity_score'] = round(score, 3)
            result.append(course_info)

        return result

    def get_course_details(self, course_id: int) -> Optional[Dict]:
        """Get detailed information about a course"""
        course = self.courses_df[self.courses_df['course_id'] == course_id]

        if course.empty:
            return None

        return course.iloc[0].to_dict()

    def get_user_stats(self, user_id: int) -> Dict:
        """Get statistics about a user's rating history"""
        user_ratings = self.ratings_df[self.ratings_df['user_id'] == user_id]

        if user_ratings.empty:
            return {
                'user_id': user_id,
                'num_ratings': 0,
                'avg_rating': 0.0,
                'user_type': 'new'
            }

        num_ratings = len(user_ratings)

        if num_ratings < 5:
            user_type = 'new'
        elif num_ratings < 15:
            user_type = 'moderate'
        else:
            user_type = 'active'

        return {
            'user_id': user_id,
            'num_ratings': num_ratings,
            'avg_rating': round(user_ratings['rating'].mean(), 2),
            'min_rating': int(user_ratings['rating'].min()),
            'max_rating': int(user_ratings['rating'].max()),
            'user_type': user_type,
            'recommended_courses': user_ratings['course_id'].tolist()
        }

    def save(self, directory: Path):
        """Save all models to directory"""
        directory.mkdir(parents=True, exist_ok=True)

        # Save individual models
        self.content_model.save(directory / 'content_model.pkl')
        self.collaborative_model.save(directory / 'collaborative_model.pkl')

        # Save hybrid model metadata
        metadata = {
            'content_weight': self.content_weight,
            'collaborative_weight': self.collaborative_weight,
            'courses_df': self.courses_df,
            'ratings_df': self.ratings_df,
            'is_fitted': self.is_fitted
        }

        with open(directory / 'hybrid_metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)

        logger.info(f"Hybrid model saved to {directory}")

    def load(self, directory: Path):
        """Load all models from directory"""
        # Load individual models
        self.content_model.load(directory / 'content_model.pkl')
        self.collaborative_model.load(directory / 'collaborative_model.pkl')

        # Load metadata
        with open(directory / 'hybrid_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)

        self.content_weight = metadata['content_weight']
        self.collaborative_weight = metadata['collaborative_weight']
        self.courses_df = metadata['courses_df']
        self.ratings_df = metadata['ratings_df']
        self.is_fitted = metadata['is_fitted']

        logger.info(f"Hybrid model loaded from {directory}")
