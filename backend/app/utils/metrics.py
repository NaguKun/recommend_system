"""
Evaluation metrics for recommendation systems
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RecommenderMetrics:
    """Calculate evaluation metrics for recommendation systems"""

    @staticmethod
    def precision_at_k(recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        Precision@K: Proportion of recommended items in top-K that are relevant

        Args:
            recommended: List of recommended item IDs (ordered by score)
            relevant: List of relevant item IDs
            k: Number of top recommendations to consider

        Returns:
            Precision@K score (0-1)
        """
        if k <= 0:
            return 0.0

        recommended_k = recommended[:k]
        relevant_set = set(relevant)

        num_relevant = len([item for item in recommended_k if item in relevant_set])

        return num_relevant / k

    @staticmethod
    def recall_at_k(recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        Recall@K: Proportion of relevant items found in top-K recommendations

        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant item IDs
            k: Number of top recommendations to consider

        Returns:
            Recall@K score (0-1)
        """
        if len(relevant) == 0:
            return 0.0

        recommended_k = recommended[:k]
        relevant_set = set(relevant)

        num_found = len([item for item in recommended_k if item in relevant_set])

        return num_found / len(relevant)

    @staticmethod
    def average_precision_at_k(recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        Average Precision@K: Average of precision values at each relevant item

        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant item IDs
            k: Number of top recommendations to consider

        Returns:
            Average Precision@K score
        """
        if len(relevant) == 0:
            return 0.0

        recommended_k = recommended[:k]
        relevant_set = set(relevant)

        precisions = []
        num_hits = 0

        for i, item in enumerate(recommended_k):
            if item in relevant_set:
                num_hits += 1
                precision_at_i = num_hits / (i + 1)
                precisions.append(precision_at_i)

        if len(precisions) == 0:
            return 0.0

        return sum(precisions) / len(precisions)

    @staticmethod
    def ndcg_at_k(recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        Normalized Discounted Cumulative Gain@K

        Measures ranking quality with position-based discounting

        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant item IDs
            k: Number of top recommendations to consider

        Returns:
            NDCG@K score (0-1)
        """
        recommended_k = recommended[:k]
        relevant_set = set(relevant)

        # DCG: sum of (relevance / log2(position + 1))
        dcg = 0.0
        for i, item in enumerate(recommended_k):
            if item in relevant_set:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because positions start at 1

        # IDCG: ideal DCG (all relevant items ranked first)
        idcg = 0.0
        for i in range(min(len(relevant), k)):
            idcg += 1.0 / np.log2(i + 2)

        if idcg == 0:
            return 0.0

        return dcg / idcg

    @staticmethod
    def mean_average_precision(all_recommended: List[List[int]],
                               all_relevant: List[List[int]],
                               k: int = 10) -> float:
        """
        Mean Average Precision (MAP@K) across all users

        Args:
            all_recommended: List of recommendation lists for each user
            all_relevant: List of relevant item lists for each user
            k: Number of top recommendations

        Returns:
            MAP@K score
        """
        ap_scores = []

        for recommended, relevant in zip(all_recommended, all_relevant):
            ap = RecommenderMetrics.average_precision_at_k(recommended, relevant, k)
            ap_scores.append(ap)

        return np.mean(ap_scores) if ap_scores else 0.0

    @staticmethod
    def coverage(all_recommended: List[List[int]], total_items: int) -> float:
        """
        Catalog Coverage: Percentage of items that can be recommended

        Args:
            all_recommended: List of all recommendations made
            total_items: Total number of items in catalog

        Returns:
            Coverage percentage (0-100)
        """
        unique_recommended = set()
        for recommended in all_recommended:
            unique_recommended.update(recommended)

        return (len(unique_recommended) / total_items) * 100

    @staticmethod
    def evaluate_recommender(recommender, test_ratings: pd.DataFrame,
                            k: int = 10, rating_threshold: float = 4.0) -> Dict:
        """
        Comprehensive evaluation of a recommender system

        Args:
            recommender: Trained recommender instance
            test_ratings: Test set ratings DataFrame
            k: Number of recommendations
            rating_threshold: Minimum rating to consider as relevant

        Returns:
            Dictionary with all metrics
        """
        logger.info(f"Evaluating recommender with K={k}, threshold={rating_threshold}")

        all_recommended = []
        all_relevant = []
        precision_scores = []
        recall_scores = []
        ndcg_scores = []

        # Get unique users
        test_users = test_ratings['user_id'].unique()

        for user_id in test_users:
            # Get test items for this user (relevant items)
            user_test = test_ratings[test_ratings['user_id'] == user_id]
            relevant_items = user_test[
                user_test['rating'] >= rating_threshold
            ]['course_id'].tolist()

            if len(relevant_items) == 0:
                continue

            # Get recommendations
            try:
                recommendations = recommender.recommend(user_id, top_k=k, exclude_rated=True)

                if isinstance(recommendations, list) and len(recommendations) > 0:
                    if isinstance(recommendations[0], dict):
                        recommended_items = [rec['course_id'] for rec in recommendations]
                    else:
                        recommended_items = [rec[0] for rec in recommendations]
                else:
                    recommended_items = []

                all_recommended.append(recommended_items)
                all_relevant.append(relevant_items)

                # Calculate metrics for this user
                precision = RecommenderMetrics.precision_at_k(
                    recommended_items, relevant_items, k
                )
                recall = RecommenderMetrics.recall_at_k(
                    recommended_items, relevant_items, k
                )
                ndcg = RecommenderMetrics.ndcg_at_k(
                    recommended_items, relevant_items, k
                )

                precision_scores.append(precision)
                recall_scores.append(recall)
                ndcg_scores.append(ndcg)

            except Exception as e:
                logger.warning(f"Error evaluating user {user_id}: {e}")
                continue

        # Calculate overall metrics
        results = {
            'precision@k': np.mean(precision_scores) if precision_scores else 0.0,
            'recall@k': np.mean(recall_scores) if recall_scores else 0.0,
            'ndcg@k': np.mean(ndcg_scores) if ndcg_scores else 0.0,
            'map@k': RecommenderMetrics.mean_average_precision(
                all_recommended, all_relevant, k
            ),
            'coverage': RecommenderMetrics.coverage(
                all_recommended,
                test_ratings['course_id'].nunique()
            ),
            'num_users_evaluated': len(precision_scores)
        }

        # Calculate F1 score
        if results['precision@k'] + results['recall@k'] > 0:
            results['f1@k'] = (
                2 * results['precision@k'] * results['recall@k'] /
                (results['precision@k'] + results['recall@k'])
            )
        else:
            results['f1@k'] = 0.0

        logger.info(f"Evaluation complete: {results}")

        return results

    @staticmethod
    def compare_models(models: Dict, test_ratings: pd.DataFrame,
                      k_values: List[int] = [5, 10, 20]) -> pd.DataFrame:
        """
        Compare multiple recommendation models

        Args:
            models: Dictionary mapping model names to model instances
            test_ratings: Test ratings DataFrame
            k_values: List of K values to evaluate

        Returns:
            DataFrame with comparison results
        """
        results = []

        for model_name, model in models.items():
            logger.info(f"Evaluating {model_name}...")

            for k in k_values:
                metrics = RecommenderMetrics.evaluate_recommender(
                    model, test_ratings, k=k
                )

                results.append({
                    'model': model_name,
                    'k': k,
                    **metrics
                })

        return pd.DataFrame(results)
