"""
A/B Testing Framework for comparing recommendation models

Supports:
- Multiple model variants
- Traffic splitting
- Metrics tracking
- Statistical significance testing
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
import json
from pathlib import Path
from scipy import stats

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ABTest:
    """A/B test configuration and tracking"""

    def __init__(
        self,
        test_id: str,
        name: str,
        variants: Dict[str, any],
        traffic_splits: Dict[str, float],
        metrics: List[str] = None
    ):
        """
        Args:
            test_id: Unique test identifier
            name: Human-readable test name
            variants: Dictionary mapping variant names to model instances
            traffic_splits: Dictionary mapping variant names to traffic percentages
            metrics: List of metrics to track
        """
        self.test_id = test_id
        self.name = name
        self.variants = variants
        self.traffic_splits = traffic_splits
        self.metrics = metrics or ['ctr', 'rating', 'diversity']

        # Validate traffic splits
        total_split = sum(traffic_splits.values())
        if not (0.99 <= total_split <= 1.01):
            raise ValueError(f"Traffic splits must sum to 1.0, got {total_split}")

        # Normalize splits
        self.traffic_splits = {k: v / total_split for k, v in traffic_splits.items()}

        # Storage for results
        self.results = {variant: [] for variant in variants}
        self.start_time = datetime.now()

    def assign_variant(self, user_id: int) -> str:
        """
        Assign a user to a variant using consistent hashing

        Args:
            user_id: User ID

        Returns:
            Variant name
        """
        # Use hash for consistent assignment
        hash_value = hash(f"{self.test_id}:{user_id}") % 100 / 100.0

        cumulative = 0
        for variant, split in self.traffic_splits.items():
            cumulative += split
            if hash_value <= cumulative:
                return variant

        # Fallback to first variant
        return list(self.variants.keys())[0]

    def get_model(self, variant: str):
        """Get model for a variant"""
        return self.variants.get(variant)

    def record_interaction(self, variant: str, metrics: Dict):
        """
        Record user interaction metrics

        Args:
            variant: Variant name
            metrics: Dictionary of metric values
        """
        metrics['timestamp'] = datetime.now().isoformat()
        self.results[variant].append(metrics)

    def get_results(self) -> pd.DataFrame:
        """Get all test results as DataFrame"""
        all_results = []

        for variant, results in self.results.items():
            for result in results:
                result_copy = result.copy()
                result_copy['variant'] = variant
                all_results.append(result_copy)

        return pd.DataFrame(all_results)

    def calculate_statistics(self) -> Dict:
        """Calculate statistics for each variant"""
        df = self.get_results()

        if df.empty:
            return {}

        stats_by_variant = {}

        for variant in self.variants:
            variant_df = df[df['variant'] == variant]

            if variant_df.empty:
                stats_by_variant[variant] = {'sample_size': 0}
                continue

            variant_stats = {
                'sample_size': len(variant_df),
            }

            # Calculate statistics for each metric
            for metric in self.metrics:
                if metric in variant_df.columns:
                    values = variant_df[metric].dropna()
                    if len(values) > 0:
                        variant_stats[f'{metric}_mean'] = values.mean()
                        variant_stats[f'{metric}_std'] = values.std()
                        variant_stats[f'{metric}_median'] = values.median()

            stats_by_variant[variant] = variant_stats

        return stats_by_variant

    def compare_variants(self, metric: str = 'rating', baseline: str = None) -> Dict:
        """
        Compare variants using statistical tests

        Args:
            metric: Metric to compare
            baseline: Baseline variant name (default: first variant)

        Returns:
            Dictionary with comparison results
        """
        df = self.get_results()

        if df.empty or metric not in df.columns:
            return {}

        if baseline is None:
            baseline = list(self.variants.keys())[0]

        baseline_data = df[df['variant'] == baseline][metric].dropna()

        if len(baseline_data) < 2:
            return {'error': 'Insufficient data for baseline'}

        comparisons = {}

        for variant in self.variants:
            if variant == baseline:
                continue

            variant_data = df[df['variant'] == variant][metric].dropna()

            if len(variant_data) < 2:
                comparisons[variant] = {'error': 'Insufficient data'}
                continue

            # Perform t-test
            t_stat, p_value = stats.ttest_ind(baseline_data, variant_data)

            # Calculate effect size (Cohen's d)
            pooled_std = np.sqrt(
                (baseline_data.std()**2 + variant_data.std()**2) / 2
            )
            cohens_d = (variant_data.mean() - baseline_data.mean()) / pooled_std

            # Calculate confidence interval
            ci = stats.t.interval(
                0.95,
                len(variant_data) - 1,
                loc=variant_data.mean(),
                scale=stats.sem(variant_data)
            )

            comparisons[variant] = {
                'baseline_mean': float(baseline_data.mean()),
                'variant_mean': float(variant_data.mean()),
                'difference': float(variant_data.mean() - baseline_data.mean()),
                'difference_pct': float(
                    (variant_data.mean() - baseline_data.mean()) / baseline_data.mean() * 100
                ),
                'p_value': float(p_value),
                'significant': p_value < 0.05,
                'cohens_d': float(cohens_d),
                'confidence_interval': [float(ci[0]), float(ci[1])],
                't_statistic': float(t_stat)
            }

        return {
            'baseline': baseline,
            'metric': metric,
            'comparisons': comparisons
        }

    def get_winner(self, metric: str = 'rating', significance_level: float = 0.05) -> Optional[str]:
        """
        Determine winning variant based on statistical significance

        Args:
            metric: Metric to evaluate
            significance_level: P-value threshold

        Returns:
            Winning variant name or None
        """
        comparison = self.compare_variants(metric)

        if 'comparisons' not in comparison:
            return None

        baseline = comparison['baseline']
        best_variant = baseline
        best_mean = comparison['comparisons'].get(
            list(self.variants.keys())[1] if len(self.variants) > 1 else baseline,
            {}
        ).get('baseline_mean', 0)

        for variant, results in comparison['comparisons'].items():
            if 'error' in results:
                continue

            if results['significant'] and results['variant_mean'] > best_mean:
                best_variant = variant
                best_mean = results['variant_mean']

        return best_variant

    def export_results(self, filepath: Path):
        """Export test results to JSON"""
        export_data = {
            'test_id': self.test_id,
            'name': self.name,
            'start_time': self.start_time.isoformat(),
            'variants': list(self.variants.keys()),
            'traffic_splits': self.traffic_splits,
            'statistics': self.calculate_statistics(),
            'comparisons': {
                metric: self.compare_variants(metric)
                for metric in self.metrics
            }
        }

        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)

        logger.info(f"Exported test results to {filepath}")


class ABTestManager:
    """Manage multiple A/B tests"""

    def __init__(self):
        self.tests: Dict[str, ABTest] = {}

    def create_test(
        self,
        test_id: str,
        name: str,
        variants: Dict[str, any],
        traffic_splits: Dict[str, float],
        metrics: List[str] = None
    ) -> ABTest:
        """Create and register a new A/B test"""
        if test_id in self.tests:
            raise ValueError(f"Test {test_id} already exists")

        test = ABTest(test_id, name, variants, traffic_splits, metrics)
        self.tests[test_id] = test

        logger.info(f"Created A/B test: {name} ({test_id})")
        return test

    def get_test(self, test_id: str) -> Optional[ABTest]:
        """Get an existing test"""
        return self.tests.get(test_id)

    def get_variant(self, test_id: str, user_id: int) -> Tuple[str, any]:
        """
        Get assigned variant and model for a user

        Args:
            test_id: Test ID
            user_id: User ID

        Returns:
            Tuple of (variant_name, model)
        """
        test = self.get_test(test_id)
        if not test:
            raise ValueError(f"Test {test_id} not found")

        variant = test.assign_variant(user_id)
        model = test.get_model(variant)

        return variant, model

    def record_interaction(self, test_id: str, variant: str, metrics: Dict):
        """Record interaction for a test"""
        test = self.get_test(test_id)
        if test:
            test.record_interaction(variant, metrics)

    def list_tests(self) -> List[Dict]:
        """List all active tests"""
        return [
            {
                'test_id': test.test_id,
                'name': test.name,
                'variants': list(test.variants.keys()),
                'start_time': test.start_time.isoformat()
            }
            for test in self.tests.values()
        ]

    def get_test_summary(self, test_id: str) -> Dict:
        """Get summary statistics for a test"""
        test = self.get_test(test_id)
        if not test:
            return {}

        return {
            'test_id': test.test_id,
            'name': test.name,
            'start_time': test.start_time.isoformat(),
            'duration_hours': (datetime.now() - test.start_time).total_seconds() / 3600,
            'variants': list(test.variants.keys()),
            'statistics': test.calculate_statistics(),
            'winner': test.get_winner()
        }


# Global A/B test manager
ab_test_manager = ABTestManager()


def get_ab_manager() -> ABTestManager:
    """Get global A/B test manager"""
    return ab_test_manager
