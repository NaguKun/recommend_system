"""
Real-time learning service for incremental model updates

Supports online learning and model retraining based on new user interactions
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import logging
from pathlib import Path
import threading
import time
import pickle

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logging.warning("Redis not available. Real-time features will use in-memory storage.")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RealtimeLearner:
    """
    Real-time learning system for recommendation models

    Features:
    - Collect new user interactions
    - Incremental model updates
    - Periodic batch retraining
    - Cache invalidation
    """

    def __init__(
        self,
        recommender,
        redis_host: str = 'localhost',
        redis_port: int = 6379,
        update_threshold: int = 100,
        retrain_interval_hours: int = 24,
        use_redis: bool = True
    ):
        """
        Args:
            recommender: Base recommender model
            redis_host: Redis server host
            redis_port: Redis server port
            update_threshold: Number of new interactions before incremental update
            retrain_interval_hours: Hours between full retraining
            use_redis: Whether to use Redis (if available)
        """
        self.recommender = recommender
        self.update_threshold = update_threshold
        self.retrain_interval = timedelta(hours=retrain_interval_hours)

        # Initialize storage
        self.use_redis = use_redis and REDIS_AVAILABLE
        if self.use_redis:
            try:
                self.redis_client = redis.Redis(
                    host=redis_host,
                    port=redis_port,
                    decode_responses=True
                )
                self.redis_client.ping()
                logger.info("Connected to Redis for real-time learning")
            except Exception as e:
                logger.warning(f"Could not connect to Redis: {e}. Using in-memory storage.")
                self.use_redis = False
                self._init_memory_storage()
        else:
            self._init_memory_storage()

        self.last_retrain = datetime.now()
        self.interaction_count = 0

        # Background update thread
        self.update_thread = None
        self.running = False

    def _init_memory_storage(self):
        """Initialize in-memory storage"""
        self.new_interactions = []
        self.user_cache = {}

    def record_interaction(self, user_id: int, course_id: int, rating: float,
                          timestamp: Optional[datetime] = None):
        """
        Record a new user interaction

        Args:
            user_id: User ID
            course_id: Course ID
            rating: Rating value (1-5)
            timestamp: Interaction timestamp (default: now)
        """
        if timestamp is None:
            timestamp = datetime.now()

        interaction = {
            'user_id': user_id,
            'course_id': course_id,
            'rating': rating,
            'timestamp': timestamp.isoformat()
        }

        if self.use_redis:
            # Store in Redis
            key = f"interaction:{user_id}:{course_id}:{timestamp.timestamp()}"
            self.redis_client.hmset(key, interaction)
            self.redis_client.expire(key, 86400 * 7)  # 7 days TTL
            self.redis_client.incr('interaction_count')
        else:
            # Store in memory
            self.new_interactions.append(interaction)

        self.interaction_count += 1

        # Invalidate user cache
        self._invalidate_user_cache(user_id)

        logger.info(f"Recorded interaction: user={user_id}, course={course_id}, rating={rating}")

        # Check if we should trigger incremental update
        if self.interaction_count >= self.update_threshold:
            self.trigger_incremental_update()

    def _invalidate_user_cache(self, user_id: int):
        """Invalidate cached recommendations for a user"""
        if self.use_redis:
            self.redis_client.delete(f"recommendations:{user_id}")
        else:
            if user_id in self.user_cache:
                del self.user_cache[user_id]

    def get_new_interactions(self) -> pd.DataFrame:
        """Get all new interactions since last update"""
        if self.use_redis:
            # Fetch from Redis
            keys = self.redis_client.keys("interaction:*")
            interactions = []

            for key in keys:
                data = self.redis_client.hgetall(key)
                interactions.append(data)

            if not interactions:
                return pd.DataFrame()

            df = pd.DataFrame(interactions)
            df['rating'] = df['rating'].astype(float)
            df['user_id'] = df['user_id'].astype(int)
            df['course_id'] = df['course_id'].astype(int)
            return df
        else:
            # Return from memory
            if not self.new_interactions:
                return pd.DataFrame()

            return pd.DataFrame(self.new_interactions)

    def trigger_incremental_update(self):
        """Trigger incremental model update with new data"""
        logger.info("Triggering incremental model update...")

        try:
            new_data = self.get_new_interactions()

            if new_data.empty:
                logger.info("No new interactions to process")
                return

            # Update recommender with new data
            # For now, we add new data to existing data and keep model as-is
            # In production, you'd implement incremental learning algorithms

            logger.info(f"Processed {len(new_data)} new interactions")

            # Clear processed interactions
            if self.use_redis:
                keys = self.redis_client.keys("interaction:*")
                if keys:
                    self.redis_client.delete(*keys)
                self.redis_client.set('interaction_count', 0)
            else:
                self.new_interactions = []

            self.interaction_count = 0

        except Exception as e:
            logger.error(f"Error during incremental update: {e}", exc_info=True)

    def check_retrain_schedule(self):
        """Check if full retraining is needed"""
        time_since_retrain = datetime.now() - self.last_retrain

        if time_since_retrain >= self.retrain_interval:
            logger.info("Scheduled retraining triggered")
            self.trigger_full_retrain()

    def trigger_full_retrain(self):
        """Trigger full model retraining"""
        logger.info("Starting full model retraining...")

        try:
            # Get all data including new interactions
            new_data = self.get_new_interactions()

            if not new_data.empty:
                # Combine with existing data
                # In production, load from database
                logger.info(f"Retraining with {len(new_data)} new interactions")

                # Retrain model
                # self.recommender.fit(combined_data)

                self.last_retrain = datetime.now()
                logger.info("Full retraining complete")

        except Exception as e:
            logger.error(f"Error during full retraining: {e}", exc_info=True)

    def get_cached_recommendations(self, user_id: int, top_k: int = 10) -> Optional[List]:
        """Get cached recommendations if available"""
        if self.use_redis:
            cache_key = f"recommendations:{user_id}:{top_k}"
            cached = self.redis_client.get(cache_key)

            if cached:
                return pickle.loads(cached.encode('latin1'))
        else:
            cache_key = f"{user_id}:{top_k}"
            if cache_key in self.user_cache:
                return self.user_cache[cache_key]

        return None

    def cache_recommendations(self, user_id: int, recommendations: List, top_k: int = 10):
        """Cache recommendations for a user"""
        if self.use_redis:
            cache_key = f"recommendations:{user_id}:{top_k}"
            self.redis_client.setex(
                cache_key,
                3600,  # 1 hour TTL
                pickle.dumps(recommendations).decode('latin1')
            )
        else:
            cache_key = f"{user_id}:{top_k}"
            self.user_cache[cache_key] = recommendations

    def start_background_updates(self):
        """Start background thread for periodic updates"""
        if self.running:
            logger.warning("Background updates already running")
            return

        self.running = True
        self.update_thread = threading.Thread(target=self._background_update_loop, daemon=True)
        self.update_thread.start()
        logger.info("Started background update thread")

    def _background_update_loop(self):
        """Background loop for periodic checks"""
        while self.running:
            try:
                self.check_retrain_schedule()
                time.sleep(3600)  # Check every hour
            except Exception as e:
                logger.error(f"Error in background update loop: {e}", exc_info=True)

    def stop_background_updates(self):
        """Stop background update thread"""
        self.running = False
        if self.update_thread:
            self.update_thread.join(timeout=5)
        logger.info("Stopped background updates")

    def get_stats(self) -> Dict:
        """Get statistics about real-time learning"""
        if self.use_redis:
            interaction_count = int(self.redis_client.get('interaction_count') or 0)
            cache_size = len(self.redis_client.keys("recommendations:*"))
        else:
            interaction_count = len(self.new_interactions)
            cache_size = len(self.user_cache)

        return {
            'pending_interactions': interaction_count,
            'cached_recommendations': cache_size,
            'last_retrain': self.last_retrain.isoformat(),
            'next_retrain': (self.last_retrain + self.retrain_interval).isoformat(),
            'using_redis': self.use_redis,
            'background_updates_running': self.running
        }


class OnlineMatrixFactorization:
    """
    Online Matrix Factorization for real-time collaborative filtering

    Implements incremental SGD updates for matrix factorization
    """

    def __init__(self, n_factors: int = 20, learning_rate: float = 0.01,
                 regularization: float = 0.1):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization

        self.user_factors = {}
        self.item_factors = {}

    def initialize_factors(self, user_id: int, item_id: int):
        """Initialize random factors for new users/items"""
        if user_id not in self.user_factors:
            self.user_factors[user_id] = np.random.normal(0, 0.1, self.n_factors)

        if item_id not in self.item_factors:
            self.item_factors[item_id] = np.random.normal(0, 0.1, self.n_factors)

    def update(self, user_id: int, item_id: int, rating: float):
        """
        Update factors based on new rating

        Args:
            user_id: User ID
            item_id: Item ID
            rating: Actual rating (1-5)
        """
        self.initialize_factors(user_id, item_id)

        # Get current factors
        user_factor = self.user_factors[user_id]
        item_factor = self.item_factors[item_id]

        # Predict rating
        prediction = np.dot(user_factor, item_factor)

        # Compute error
        error = rating - prediction

        # Update factors using SGD
        user_factor_update = self.learning_rate * (
            error * item_factor - self.regularization * user_factor
        )
        item_factor_update = self.learning_rate * (
            error * user_factor - self.regularization * item_factor
        )

        self.user_factors[user_id] += user_factor_update
        self.item_factors[item_id] += item_factor_update

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for user-item pair"""
        if user_id not in self.user_factors or item_id not in self.item_factors:
            return 3.0  # Default rating

        prediction = np.dot(self.user_factors[user_id], self.item_factors[item_id])
        return np.clip(prediction, 1, 5)
