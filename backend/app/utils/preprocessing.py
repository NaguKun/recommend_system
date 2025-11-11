"""
Data preprocessing utilities
"""
import pandas as pd
import numpy as np
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess course and rating data for recommendation models"""

    def __init__(self, min_ratings_per_user: int = 5, min_ratings_per_course: int = 3):
        self.min_ratings_per_user = min_ratings_per_user
        self.min_ratings_per_course = min_ratings_per_course

    def clean_courses(self, courses_df: pd.DataFrame) -> pd.DataFrame:
        """Clean and prepare course data"""
        df = courses_df.copy()

        # Remove duplicates
        df = df.drop_duplicates(subset=['course_id'])

        # Handle missing values
        if 'description' in df.columns:
            df['description'] = df['description'].fillna('')

        if 'course_title' in df.columns:
            df['course_title'] = df['course_title'].fillna('Unknown Course')

        # Create combined text for content-based filtering
        text_columns = []
        if 'course_title' in df.columns:
            text_columns.append('course_title')
        if 'subject' in df.columns:
            text_columns.append('subject')
        if 'level' in df.columns:
            text_columns.append('level')
        if 'description' in df.columns:
            text_columns.append('description')

        df['combined_text'] = df[text_columns].apply(
            lambda x: ' '.join(x.astype(str)), axis=1
        )

        logger.info(f"Cleaned courses: {len(df)} courses")
        return df

    def clean_ratings(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """Clean and filter rating data"""
        df = ratings_df.copy()

        # Remove duplicates (keep last rating if user rated same course multiple times)
        df = df.drop_duplicates(subset=['user_id', 'course_id'], keep='last')

        # Remove invalid ratings
        df = df[(df['rating'] >= 1) & (df['rating'] <= 5)]

        # Filter users with too few ratings
        user_counts = df['user_id'].value_counts()
        valid_users = user_counts[user_counts >= self.min_ratings_per_user].index
        df = df[df['user_id'].isin(valid_users)]

        # Filter courses with too few ratings
        course_counts = df['course_id'].value_counts()
        valid_courses = course_counts[course_counts >= self.min_ratings_per_course].index
        df = df[df['course_id'].isin(valid_courses)]

        logger.info(f"Cleaned ratings: {len(df)} ratings from "
                   f"{df['user_id'].nunique()} users on "
                   f"{df['course_id'].nunique()} courses")

        return df

    def create_user_item_matrix(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """Create user-item rating matrix"""
        matrix = ratings_df.pivot_table(
            index='user_id',
            columns='course_id',
            values='rating',
            fill_value=0
        )

        logger.info(f"Created user-item matrix: {matrix.shape}")
        return matrix

    def split_train_test(self, ratings_df: pd.DataFrame,
                        test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split ratings into train and test sets"""
        # Ensure each user has ratings in both sets
        train_list = []
        test_list = []

        for user_id in ratings_df['user_id'].unique():
            user_ratings = ratings_df[ratings_df['user_id'] == user_id]

            if len(user_ratings) < 2:
                train_list.append(user_ratings)
                continue

            n_test = max(1, int(len(user_ratings) * test_size))
            test_indices = np.random.choice(user_ratings.index, n_test, replace=False)

            test_list.append(user_ratings.loc[test_indices])
            train_list.append(user_ratings.drop(test_indices))

        train_df = pd.concat(train_list, ignore_index=True)
        test_df = pd.concat(test_list, ignore_index=True)

        logger.info(f"Train set: {len(train_df)} ratings, Test set: {len(test_df)} ratings")

        return train_df, test_df

    def normalize_ratings(self, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """Normalize ratings by user mean"""
        df = ratings_df.copy()

        user_means = df.groupby('user_id')['rating'].transform('mean')
        df['normalized_rating'] = df['rating'] - user_means

        return df
