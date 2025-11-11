"""
Dataset adapters for different recommendation domains

Supports:
- Coursera courses
- MovieLens movies
- Spotify music
- Netflix shows
- Amazon products
"""
import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetAdapter:
    """Base class for dataset adapters"""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def load_and_transform(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load and transform dataset to standard format

        Returns:
            Tuple of (items_df, ratings_df)
            - items_df: DataFrame with 'course_id', 'course_title', 'subject', 'level', 'description'
            - ratings_df: DataFrame with 'user_id', 'course_id', 'rating'
        """
        raise NotImplementedError


class CourseraAdapter(DatasetAdapter):
    """Adapter for Coursera dataset"""

    def load_and_transform(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load Coursera courses dataset

        Expected files:
        - courses.csv: course_id, name, institution, course_url, description, difficulty_level
        - reviews.csv: user_id, course_id, rating, review_text
        """
        logger.info("Loading Coursera dataset...")

        courses_file = self.data_dir / "coursera_courses.csv"
        ratings_file = self.data_dir / "coursera_reviews.csv"

        if not courses_file.exists():
            raise FileNotFoundError(f"Coursera courses file not found: {courses_file}")

        # Load courses
        courses_raw = pd.read_csv(courses_file)

        # Transform to standard format
        courses_df = pd.DataFrame({
            'course_id': courses_raw.get('course_id', courses_raw.index),
            'course_title': courses_raw.get('name', courses_raw.get('course_name', 'Unknown')),
            'subject': courses_raw.get('institution', 'General'),
            'level': courses_raw.get('difficulty_level', 'Intermediate'),
            'description': courses_raw.get('description', ''),
            'price': 0.0,  # Coursera specific
            'subscribers': courses_raw.get('enrollment_count', 0),
            'num_reviews': 0,
            'num_lectures': courses_raw.get('num_lectures', 20),
            'content_duration': courses_raw.get('duration_hours', 10)
        })

        # Load ratings if available
        if ratings_file.exists():
            ratings_raw = pd.read_csv(ratings_file)
            ratings_df = pd.DataFrame({
                'user_id': ratings_raw['user_id'],
                'course_id': ratings_raw['course_id'],
                'rating': ratings_raw['rating']
            })
        else:
            # Generate synthetic ratings
            logger.warning("Ratings file not found, generating synthetic ratings...")
            ratings_df = self._generate_synthetic_ratings(courses_df)

        logger.info(f"Loaded {len(courses_df)} Coursera courses, {len(ratings_df)} ratings")

        return courses_df, ratings_df

    def _generate_synthetic_ratings(self, courses_df: pd.DataFrame, num_users: int = 200) -> pd.DataFrame:
        """Generate synthetic ratings"""
        ratings = []
        course_ids = courses_df['course_id'].values

        for user_id in range(1, num_users + 1):
            num_ratings = np.random.randint(5, 20)
            rated_courses = np.random.choice(course_ids, num_ratings, replace=False)

            for course_id in rated_courses:
                rating = np.random.choice([3, 4, 5], p=[0.1, 0.3, 0.6])
                ratings.append({
                    'user_id': user_id,
                    'course_id': course_id,
                    'rating': rating
                })

        return pd.DataFrame(ratings)


class MovieLensAdapter(DatasetAdapter):
    """Adapter for MovieLens dataset"""

    def load_and_transform(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load MovieLens movies dataset

        Expected files:
        - movies.csv: movieId, title, genres
        - ratings.csv: userId, movieId, rating, timestamp
        """
        logger.info("Loading MovieLens dataset...")

        movies_file = self.data_dir / "movies.csv"
        ratings_file = self.data_dir / "ratings.csv"

        if not movies_file.exists():
            raise FileNotFoundError(f"Movies file not found: {movies_file}")

        # Load movies
        movies_raw = pd.read_csv(movies_file)

        # Extract year from title
        movies_raw['year'] = movies_raw['title'].str.extract(r'\((\d{4})\)')

        # Transform to standard format
        courses_df = pd.DataFrame({
            'course_id': movies_raw['movieId'],
            'course_title': movies_raw['title'],
            'subject': movies_raw['genres'].str.split('|').str[0],  # First genre
            'level': 'All Ages',
            'description': movies_raw['title'] + ' - ' + movies_raw['genres'],
            'price': 0.0,
            'subscribers': 0,
            'num_reviews': 0,
            'num_lectures': 1,
            'content_duration': 2  # Approximate movie duration
        })

        # Load ratings
        if ratings_file.exists():
            ratings_raw = pd.read_csv(ratings_file)
            ratings_df = pd.DataFrame({
                'user_id': ratings_raw['userId'],
                'course_id': ratings_raw['movieId'],
                'rating': ratings_raw['rating']
            })
        else:
            raise FileNotFoundError(f"Ratings file not found: {ratings_file}")

        logger.info(f"Loaded {len(courses_df)} movies, {len(ratings_df)} ratings")

        return courses_df, ratings_df


class SpotifyAdapter(DatasetAdapter):
    """Adapter for Spotify music dataset"""

    def load_and_transform(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load Spotify music dataset

        Expected files:
        - tracks.csv: track_id, track_name, artist_name, album_name, genre, popularity
        - user_listening.csv: user_id, track_id, play_count
        """
        logger.info("Loading Spotify dataset...")

        tracks_file = self.data_dir / "spotify_tracks.csv"
        listening_file = self.data_dir / "user_listening.csv"

        if not tracks_file.exists():
            raise FileNotFoundError(f"Tracks file not found: {tracks_file}")

        # Load tracks
        tracks_raw = pd.read_csv(tracks_file)

        # Transform to standard format
        courses_df = pd.DataFrame({
            'course_id': tracks_raw.get('track_id', tracks_raw.index),
            'course_title': tracks_raw['track_name'] + ' - ' + tracks_raw['artist_name'],
            'subject': tracks_raw.get('genre', 'Music'),
            'level': 'All',
            'description': (
                tracks_raw['track_name'] + ' by ' +
                tracks_raw['artist_name'] + ' from ' +
                tracks_raw.get('album_name', 'Unknown Album')
            ),
            'price': 0.0,
            'subscribers': tracks_raw.get('popularity', 50),
            'num_reviews': 0,
            'num_lectures': 1,
            'content_duration': tracks_raw.get('duration_ms', 180000) / 60000  # Convert to minutes
        })

        # Load listening data and convert to ratings
        if listening_file.exists():
            listening_raw = pd.read_csv(listening_file)

            # Convert play count to rating (1-5 scale)
            max_plays = listening_raw['play_count'].max()
            listening_raw['rating'] = (
                (listening_raw['play_count'] / max_plays * 4) + 1
            ).clip(1, 5).round()

            ratings_df = pd.DataFrame({
                'user_id': listening_raw['user_id'],
                'course_id': listening_raw['track_id'],
                'rating': listening_raw['rating']
            })
        else:
            # Generate synthetic ratings
            logger.warning("Listening data not found, generating synthetic ratings...")
            ratings_df = self._generate_synthetic_ratings(courses_df)

        logger.info(f"Loaded {len(courses_df)} tracks, {len(ratings_df)} ratings")

        return courses_df, ratings_df

    def _generate_synthetic_ratings(self, courses_df: pd.DataFrame, num_users: int = 200) -> pd.DataFrame:
        """Generate synthetic ratings based on popularity"""
        ratings = []
        track_ids = courses_df['course_id'].values
        popularity = courses_df['subscribers'].values / 100  # Normalize

        for user_id in range(1, num_users + 1):
            num_ratings = np.random.randint(20, 100)

            # Sample tracks weighted by popularity
            weights = popularity / popularity.sum()
            rated_tracks = np.random.choice(track_ids, num_ratings, replace=False, p=weights)

            for track_id in rated_tracks:
                rating = np.random.choice([3, 4, 5], p=[0.2, 0.3, 0.5])
                ratings.append({
                    'user_id': user_id,
                    'course_id': track_id,
                    'rating': rating
                })

        return pd.DataFrame(ratings)


class NetflixAdapter(DatasetAdapter):
    """Adapter for Netflix shows dataset"""

    def load_and_transform(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load Netflix shows dataset

        Expected files:
        - netflix_titles.csv: show_id, type, title, director, cast, country, date_added,
                             release_year, rating, duration, listed_in, description
        """
        logger.info("Loading Netflix dataset...")

        titles_file = self.data_dir / "netflix_titles.csv"

        if not titles_file.exists():
            raise FileNotFoundError(f"Netflix titles file not found: {titles_file}")

        # Load titles
        titles_raw = pd.read_csv(titles_file)

        # Transform to standard format
        courses_df = pd.DataFrame({
            'course_id': titles_raw.get('show_id', titles_raw.index),
            'course_title': titles_raw['title'],
            'subject': titles_raw.get('listed_in', '').str.split(',').str[0].str.strip(),
            'level': titles_raw.get('rating', 'TV-MA'),
            'description': titles_raw.get('description', ''),
            'price': 0.0,
            'subscribers': 0,
            'num_reviews': 0,
            'num_lectures': 1,
            'content_duration': self._parse_duration(titles_raw.get('duration', '90 min'))
        })

        # Generate synthetic ratings (Netflix doesn't provide user ratings publicly)
        logger.info("Generating synthetic ratings for Netflix shows...")
        ratings_df = self._generate_synthetic_ratings(courses_df)

        logger.info(f"Loaded {len(courses_df)} shows, {len(ratings_df)} ratings")

        return courses_df, ratings_df

    def _parse_duration(self, duration_series: pd.Series) -> pd.Series:
        """Parse duration string to numeric hours"""
        def parse(dur):
            if pd.isna(dur):
                return 1.5
            dur = str(dur).lower()
            if 'season' in dur:
                # Assume 10 hours per season
                seasons = int(dur.split()[0])
                return seasons * 10
            elif 'min' in dur:
                minutes = int(dur.split()[0])
                return minutes / 60
            return 1.5

        return duration_series.apply(parse)

    def _generate_synthetic_ratings(self, courses_df: pd.DataFrame, num_users: int = 200) -> pd.DataFrame:
        """Generate synthetic ratings"""
        ratings = []
        show_ids = courses_df['course_id'].values

        for user_id in range(1, num_users + 1):
            num_ratings = np.random.randint(10, 50)
            rated_shows = np.random.choice(show_ids, num_ratings, replace=False)

            for show_id in rated_shows:
                rating = np.random.choice([3, 4, 5], p=[0.15, 0.35, 0.5])
                ratings.append({
                    'user_id': user_id,
                    'course_id': show_id,
                    'rating': rating
                })

        return pd.DataFrame(ratings)


class AmazonAdapter(DatasetAdapter):
    """Adapter for Amazon products dataset"""

    def load_and_transform(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load Amazon products dataset

        Expected files:
        - products.csv: asin, title, category, price, brand, description
        - reviews.csv: user_id, asin, rating, timestamp
        """
        logger.info("Loading Amazon dataset...")

        products_file = self.data_dir / "amazon_products.csv"
        reviews_file = self.data_dir / "amazon_reviews.csv"

        if not products_file.exists():
            raise FileNotFoundError(f"Products file not found: {products_file}")

        # Load products
        products_raw = pd.read_csv(products_file)

        # Transform to standard format
        courses_df = pd.DataFrame({
            'course_id': products_raw.get('asin', products_raw.index),
            'course_title': products_raw['title'],
            'subject': products_raw.get('category', 'General'),
            'level': products_raw.get('brand', 'Unknown'),
            'description': products_raw.get('description', ''),
            'price': products_raw.get('price', 0.0),
            'subscribers': 0,
            'num_reviews': 0,
            'num_lectures': 1,
            'content_duration': 0
        })

        # Load reviews
        if reviews_file.exists():
            reviews_raw = pd.read_csv(reviews_file)
            ratings_df = pd.DataFrame({
                'user_id': reviews_raw['user_id'],
                'course_id': reviews_raw['asin'],
                'rating': reviews_raw['rating']
            })
        else:
            logger.warning("Reviews file not found, generating synthetic ratings...")
            ratings_df = self._generate_synthetic_ratings(courses_df)

        logger.info(f"Loaded {len(courses_df)} products, {len(ratings_df)} ratings")

        return courses_df, ratings_df

    def _generate_synthetic_ratings(self, courses_df: pd.DataFrame, num_users: int = 200) -> pd.DataFrame:
        """Generate synthetic ratings"""
        ratings = []
        product_ids = courses_df['course_id'].values

        for user_id in range(1, num_users + 1):
            num_ratings = np.random.randint(5, 30)
            rated_products = np.random.choice(product_ids, num_ratings, replace=False)

            for product_id in rated_products:
                rating = np.random.choice([3, 4, 5], p=[0.1, 0.3, 0.6])
                ratings.append({
                    'user_id': user_id,
                    'course_id': product_id,
                    'rating': rating
                })

        return pd.DataFrame(ratings)


def get_adapter(dataset_type: str, data_dir: Path) -> DatasetAdapter:
    """
    Factory function to get appropriate dataset adapter

    Args:
        dataset_type: Type of dataset ('coursera', 'movielens', 'spotify', 'netflix', 'amazon', 'udemy')
        data_dir: Directory containing dataset files

    Returns:
        DatasetAdapter instance
    """
    adapters = {
        'coursera': CourseraAdapter,
        'movielens': MovieLensAdapter,
        'spotify': SpotifyAdapter,
        'netflix': NetflixAdapter,
        'amazon': AmazonAdapter,
    }

    adapter_class = adapters.get(dataset_type.lower())
    if not adapter_class:
        raise ValueError(f"Unknown dataset type: {dataset_type}. Available: {list(adapters.keys())}")

    return adapter_class(data_dir)


def load_dataset(dataset_type: str, data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load any supported dataset

    Args:
        dataset_type: Type of dataset
        data_dir: Directory containing dataset files

    Returns:
        Tuple of (items_df, ratings_df)
    """
    adapter = get_adapter(dataset_type, data_dir)
    return adapter.load_and_transform()
