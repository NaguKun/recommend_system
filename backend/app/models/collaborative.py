"""
Collaborative filtering recommendation
"""
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
from typing import List, Tuple, Dict
import pickle
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CollaborativeRecommender:
    """
    Collaborative filtering using multiple approaches:
    - User-based CF
    - Item-based CF
    - Matrix Factorization (SVD)
    """

    def __init__(self, method: str = 'svd'):
        """
        Args:
            method: 'user_based', 'item_based', or 'svd'
        """
        self.method = method
        self.user_item_matrix = None
        self.user_similarity = None
        self.item_similarity = None
        self.svd_model = None
        self.ratings_df = None
        self.courses_df = None

    def fit(self, ratings_df: pd.DataFrame, courses_df: pd.DataFrame = None):
        """
        Fit the collaborative filtering model

        Args:
            ratings_df: DataFrame with 'user_id', 'course_id', 'rating'
            courses_df: Optional DataFrame with course information
        """
        self.ratings_df = ratings_df.copy()
        self.courses_df = courses_df

        if self.method in ['user_based', 'item_based']:
            self._fit_memory_based()
        elif self.method == 'svd':
            self._fit_model_based()
        else:
            raise ValueError(f"Unknown method: {self.method}")

        logger.info(f"Collaborative filtering ({self.method}) fitted")

    def _fit_memory_based(self):
        """Fit user-based or item-based collaborative filtering"""
        # Create user-item matrix
        self.user_item_matrix = self.ratings_df.pivot_table(
            index='user_id',
            columns='course_id',
            values='rating',
            fill_value=0
        )

        if self.method == 'user_based':
            # Compute user similarity
            logger.info("Computing user similarity matrix...")
            self.user_similarity = cosine_similarity(self.user_item_matrix)
            self.user_similarity = pd.DataFrame(
                self.user_similarity,
                index=self.user_item_matrix.index,
                columns=self.user_item_matrix.index
            )

        elif self.method == 'item_based':
            # Compute item similarity
            logger.info("Computing item similarity matrix...")
            self.item_similarity = cosine_similarity(self.user_item_matrix.T)
            self.item_similarity = pd.DataFrame(
                self.item_similarity,
                index=self.user_item_matrix.columns,
                columns=self.user_item_matrix.columns
            )

    def _fit_model_based(self):
        """Fit SVD matrix factorization model"""
        # Prepare data for Surprise library
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            self.ratings_df[['user_id', 'course_id', 'rating']],
            reader
        )

        # Train SVD
        logger.info("Training SVD model...")
        self.svd_model = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
        trainset = data.build_full_trainset()
        self.svd_model.fit(trainset)

    def predict(self, user_id: int, course_id: int) -> float:
        """
        Predict rating for a user-course pair

        Args:
            user_id: User ID
            course_id: Course ID

        Returns:
            Predicted rating
        """
        if self.method == 'svd':
            prediction = self.svd_model.predict(user_id, course_id)
            return prediction.est

        elif self.method == 'user_based':
            return self._predict_user_based(user_id, course_id)

        elif self.method == 'item_based':
            return self._predict_item_based(user_id, course_id)

    def _predict_user_based(self, user_id: int, course_id: int, k: int = 10) -> float:
        """Predict using user-based CF"""
        if user_id not in self.user_similarity.index:
            return 3.0  # Default rating

        # Find k most similar users who rated this course
        similar_users = self.user_similarity[user_id].sort_values(ascending=False)

        # Get ratings from similar users
        relevant_ratings = []
        relevant_similarities = []

        for sim_user_id, similarity in similar_users.items():
            if sim_user_id == user_id:
                continue

            if course_id in self.user_item_matrix.columns:
                rating = self.user_item_matrix.loc[sim_user_id, course_id]
                if rating > 0:
                    relevant_ratings.append(rating)
                    relevant_similarities.append(similarity)

                if len(relevant_ratings) >= k:
                    break

        if not relevant_ratings:
            return 3.0

        # Weighted average
        numerator = sum(r * s for r, s in zip(relevant_ratings, relevant_similarities))
        denominator = sum(relevant_similarities)

        return numerator / denominator if denominator > 0 else 3.0

    def _predict_item_based(self, user_id: int, course_id: int, k: int = 10) -> float:
        """Predict using item-based CF"""
        if user_id not in self.user_item_matrix.index:
            return 3.0

        if course_id not in self.item_similarity.index:
            return 3.0

        # Get courses rated by this user
        user_ratings = self.user_item_matrix.loc[user_id]
        rated_courses = user_ratings[user_ratings > 0]

        if len(rated_courses) == 0:
            return 3.0

        # Find k most similar courses
        similar_courses = self.item_similarity[course_id].sort_values(ascending=False)

        relevant_ratings = []
        relevant_similarities = []

        for sim_course_id, similarity in similar_courses.items():
            if sim_course_id == course_id:
                continue

            if sim_course_id in rated_courses.index:
                rating = rated_courses[sim_course_id]
                relevant_ratings.append(rating)
                relevant_similarities.append(similarity)

                if len(relevant_ratings) >= k:
                    break

        if not relevant_ratings:
            return 3.0

        # Weighted average
        numerator = sum(r * s for r, s in zip(relevant_ratings, relevant_similarities))
        denominator = sum(relevant_similarities)

        return numerator / denominator if denominator > 0 else 3.0

    def recommend(self, user_id: int, top_k: int = 10,
                 exclude_rated: bool = True) -> List[Tuple[int, float]]:
        """
        Recommend top-K courses for a user

        Args:
            user_id: User ID
            top_k: Number of recommendations
            exclude_rated: Whether to exclude already rated courses

        Returns:
            List of (course_id, predicted_rating) tuples
        """
        # Get all courses
        if self.courses_df is not None:
            all_courses = self.courses_df['course_id'].values
        else:
            all_courses = self.user_item_matrix.columns.values

        # Get courses already rated by user
        rated_courses = set()
        if exclude_rated and user_id in self.user_item_matrix.index:
            user_ratings = self.user_item_matrix.loc[user_id]
            rated_courses = set(user_ratings[user_ratings > 0].index)

        # Predict ratings for unrated courses
        predictions = []
        for course_id in all_courses:
            if course_id in rated_courses:
                continue

            predicted_rating = self.predict(user_id, course_id)
            predictions.append((int(course_id), predicted_rating))

        # Sort by predicted rating and return top K
        predictions = sorted(predictions, key=lambda x: x[1], reverse=True)[:top_k]

        return predictions

    def save(self, filepath: Path):
        """Save the model to disk"""
        model_data = {
            'method': self.method,
            'user_item_matrix': self.user_item_matrix,
            'user_similarity': self.user_similarity,
            'item_similarity': self.item_similarity,
            'svd_model': self.svd_model,
            'ratings_df': self.ratings_df,
            'courses_df': self.courses_df
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        logger.info(f"Model saved to {filepath}")

    def load(self, filepath: Path):
        """Load the model from disk"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.method = model_data['method']
        self.user_item_matrix = model_data['user_item_matrix']
        self.user_similarity = model_data['user_similarity']
        self.item_similarity = model_data['item_similarity']
        self.svd_model = model_data['svd_model']
        self.ratings_df = model_data['ratings_df']
        self.courses_df = model_data['courses_df']

        logger.info(f"Model loaded from {filepath}")
