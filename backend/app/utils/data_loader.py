"""
Data loading utilities
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Load and prepare course recommendation data"""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.courses_df: Optional[pd.DataFrame] = None
        self.ratings_df: Optional[pd.DataFrame] = None

    def load_udemy_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load Udemy course data and generate synthetic ratings

        Expected CSV columns for courses:
        - course_id, course_title, subject, level, price, subscribers,
          num_reviews, num_lectures, content_duration
        """
        try:
            courses_file = self.data_dir / "raw" / "udemy_courses.csv"

            if not courses_file.exists():
                logger.warning("Udemy dataset not found. Creating sample data...")
                return self._create_sample_data()

            # Load courses
            self.courses_df = pd.read_csv(courses_file)
            logger.info(f"Loaded {len(self.courses_df)} courses")

            # Generate synthetic ratings if not exists
            ratings_file = self.data_dir / "raw" / "ratings.csv"
            if ratings_file.exists():
                self.ratings_df = pd.read_csv(ratings_file)
            else:
                logger.info("Generating synthetic ratings...")
                self.ratings_df = self._generate_synthetic_ratings()

            return self.courses_df, self.ratings_df

        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return self._create_sample_data()

    def _create_sample_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Create sample course and rating data for demonstration"""
        logger.info("Creating sample dataset...")

        # Sample courses
        courses = {
            'course_id': range(1, 51),
            'course_title': [
                'Python for Data Science', 'Machine Learning A-Z', 'Web Development Bootcamp',
                'Deep Learning Specialization', 'JavaScript Mastery', 'React - The Complete Guide',
                'Angular - The Complete Guide', 'Node.js Masterclass', 'SQL for Beginners',
                'Advanced SQL', 'Data Structures and Algorithms', 'System Design Interview',
                'AWS Certified Solutions Architect', 'Docker and Kubernetes', 'DevOps Fundamentals',
                'Git and GitHub', 'Linux Administration', 'Cybersecurity Fundamentals',
                'Ethical Hacking', 'Network Security', 'Java Programming', 'C++ Programming',
                'Go Programming', 'Rust Programming', 'Swift for iOS', 'Android Development',
                'Flutter & Dart', 'React Native', 'Vue.js Complete Guide', 'TypeScript Masterclass',
                'GraphQL with React', 'Django for Beginners', 'Flask Web Development',
                'FastAPI Modern APIs', 'Spring Boot Microservices', 'ASP.NET Core',
                'Ruby on Rails', 'PHP & Laravel', 'MongoDB Complete Guide', 'PostgreSQL Mastery',
                'Redis In-Depth', 'Elasticsearch Essentials', 'Apache Kafka', 'RabbitMQ',
                'Microservices Architecture', 'Cloud Computing Fundamentals', 'Azure Fundamentals',
                'Google Cloud Platform', 'Terraform Infrastructure', 'Ansible Automation'
            ][:50],
            'subject': np.random.choice(
                ['Programming', 'Data Science', 'Web Development', 'Cloud Computing',
                 'DevOps', 'Mobile Development', 'Database', 'Security'], 50
            ),
            'level': np.random.choice(['Beginner', 'Intermediate', 'Advanced'], 50),
            'price': np.random.choice([9.99, 19.99, 29.99, 49.99, 79.99], 50),
            'subscribers': np.random.randint(100, 10000, 50),
            'num_reviews': np.random.randint(10, 1000, 50),
            'num_lectures': np.random.randint(20, 200, 50),
            'content_duration': np.random.randint(5, 50, 50),
        }

        self.courses_df = pd.DataFrame(courses)

        # Add course descriptions
        self.courses_df['description'] = self.courses_df.apply(
            lambda row: f"Learn {row['course_title']} at {row['level']} level. "
                       f"Comprehensive {row['subject']} course with {row['num_lectures']} lectures "
                       f"covering all essential topics and hands-on projects.",
            axis=1
        )

        # Generate synthetic ratings
        self.ratings_df = self._generate_synthetic_ratings()

        # Save sample data
        self.courses_df.to_csv(self.data_dir / "raw" / "udemy_courses.csv", index=False)
        self.ratings_df.to_csv(self.data_dir / "raw" / "ratings.csv", index=False)

        logger.info(f"Created {len(self.courses_df)} courses and {len(self.ratings_df)} ratings")

        return self.courses_df, self.ratings_df

    def _generate_synthetic_ratings(self, num_users: int = 200,
                                   ratings_per_user: int = 15) -> pd.DataFrame:
        """Generate realistic synthetic user ratings"""
        ratings_list = []

        course_ids = self.courses_df['course_id'].values

        for user_id in range(1, num_users + 1):
            # Each user rates random courses
            num_ratings = np.random.randint(5, ratings_per_user + 1)
            rated_courses = np.random.choice(course_ids, num_ratings, replace=False)

            for course_id in rated_courses:
                # Generate realistic ratings (skewed towards higher ratings)
                rating = np.random.choice([3, 4, 5], p=[0.1, 0.3, 0.6])
                ratings_list.append({
                    'user_id': user_id,
                    'course_id': int(course_id),
                    'rating': rating
                })

        return pd.DataFrame(ratings_list)

    def get_course_info(self, course_id: int) -> dict:
        """Get detailed information about a course"""
        if self.courses_df is None:
            self.load_udemy_data()

        course = self.courses_df[self.courses_df['course_id'] == course_id]
        if course.empty:
            return {}

        return course.iloc[0].to_dict()

    def get_user_ratings(self, user_id: int) -> pd.DataFrame:
        """Get all ratings by a specific user"""
        if self.ratings_df is None:
            self.load_udemy_data()

        return self.ratings_df[self.ratings_df['user_id'] == user_id]
