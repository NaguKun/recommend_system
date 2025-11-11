"""
Neural Collaborative Filtering (NCF) using PyTorch

Implements the NCF architecture from:
"Neural Collaborative Filtering" (He et al., 2017)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import logging
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RatingDataset(Dataset):
    """PyTorch Dataset for user-item ratings"""

    def __init__(self, user_ids: np.ndarray, item_ids: np.ndarray, ratings: np.ndarray):
        self.user_ids = torch.LongTensor(user_ids)
        self.item_ids = torch.LongTensor(item_ids)
        self.ratings = torch.FloatTensor(ratings)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.user_ids[idx], self.item_ids[idx], self.ratings[idx]


class NCFModel(nn.Module):
    """
    Neural Collaborative Filtering Model

    Combines Generalized Matrix Factorization (GMF) and Multi-Layer Perceptron (MLP)
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        hidden_layers: List[int] = [128, 64, 32],
        dropout: float = 0.2
    ):
        super(NCFModel, self).__init__()

        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim

        # GMF embeddings
        self.user_embedding_gmf = nn.Embedding(num_users, embedding_dim)
        self.item_embedding_gmf = nn.Embedding(num_items, embedding_dim)

        # MLP embeddings
        self.user_embedding_mlp = nn.Embedding(num_users, embedding_dim)
        self.item_embedding_mlp = nn.Embedding(num_items, embedding_dim)

        # MLP layers
        mlp_layers = []
        input_dim = embedding_dim * 2

        for hidden_dim in hidden_layers:
            mlp_layers.append(nn.Linear(input_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim

        self.mlp = nn.Sequential(*mlp_layers)

        # Final prediction layer
        self.prediction = nn.Linear(hidden_layers[-1] + embedding_dim, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights"""
        nn.init.normal_(self.user_embedding_gmf.weight, std=0.01)
        nn.init.normal_(self.item_embedding_gmf.weight, std=0.01)
        nn.init.normal_(self.user_embedding_mlp.weight, std=0.01)
        nn.init.normal_(self.item_embedding_mlp.weight, std=0.01)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            user_ids: Tensor of user IDs
            item_ids: Tensor of item IDs

        Returns:
            Predicted ratings
        """
        # GMF path
        user_emb_gmf = self.user_embedding_gmf(user_ids)
        item_emb_gmf = self.item_embedding_gmf(item_ids)
        gmf_output = user_emb_gmf * item_emb_gmf

        # MLP path
        user_emb_mlp = self.user_embedding_mlp(user_ids)
        item_emb_mlp = self.item_embedding_mlp(item_ids)
        mlp_input = torch.cat([user_emb_mlp, item_emb_mlp], dim=-1)
        mlp_output = self.mlp(mlp_input)

        # Concatenate and predict
        concat = torch.cat([gmf_output, mlp_output], dim=-1)
        prediction = self.prediction(concat)

        return prediction.squeeze()


class NCFRecommender:
    """Neural Collaborative Filtering Recommender"""

    def __init__(
        self,
        embedding_dim: int = 64,
        hidden_layers: List[int] = [128, 64, 32],
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 256,
        epochs: int = 20,
        device: str = None
    ):
        self.embedding_dim = embedding_dim
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        self.model = None
        self.user_id_map = {}
        self.item_id_map = {}
        self.reverse_user_map = {}
        self.reverse_item_map = {}
        self.courses_df = None
        self.is_fitted = False

    def _create_id_mappings(self, ratings_df: pd.DataFrame):
        """Create internal ID mappings"""
        unique_users = ratings_df['user_id'].unique()
        unique_items = ratings_df['course_id'].unique()

        self.user_id_map = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.item_id_map = {item_id: idx for idx, item_id in enumerate(unique_items)}

        self.reverse_user_map = {idx: user_id for user_id, idx in self.user_id_map.items()}
        self.reverse_item_map = {idx: item_id for item_id, idx in self.item_id_map.items()}

        logger.info(f"Created mappings: {len(self.user_id_map)} users, {len(self.item_id_map)} items")

    def fit(self, ratings_df: pd.DataFrame, courses_df: pd.DataFrame = None):
        """
        Train the NCF model

        Args:
            ratings_df: DataFrame with 'user_id', 'course_id', 'rating'
            courses_df: Optional DataFrame with course information
        """
        logger.info("Training NCF model...")

        self.courses_df = courses_df

        # Create ID mappings
        self._create_id_mappings(ratings_df)

        # Map external IDs to internal indices
        user_indices = ratings_df['user_id'].map(self.user_id_map).values
        item_indices = ratings_df['course_id'].map(self.item_id_map).values
        ratings = ratings_df['rating'].values

        # Normalize ratings to [0, 1]
        ratings_normalized = (ratings - ratings.min()) / (ratings.max() - ratings.min())

        # Create dataset and dataloader
        dataset = RatingDataset(user_indices, item_indices, ratings_normalized)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Initialize model
        self.model = NCFModel(
            num_users=len(self.user_id_map),
            num_items=len(self.item_id_map),
            embedding_dim=self.embedding_dim,
            hidden_layers=self.hidden_layers,
            dropout=self.dropout
        ).to(self.device)

        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # Training loop
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            batch_count = 0

            for user_batch, item_batch, rating_batch in dataloader:
                user_batch = user_batch.to(self.device)
                item_batch = item_batch.to(self.device)
                rating_batch = rating_batch.to(self.device)

                # Forward pass
                predictions = self.model(user_batch, item_batch)
                loss = criterion(predictions, rating_batch)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                batch_count += 1

            avg_loss = total_loss / batch_count
            logger.info(f"Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.4f}")

        self.is_fitted = True
        logger.info("NCF model training complete!")

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating for a user-item pair

        Args:
            user_id: External user ID
            item_id: External item ID

        Returns:
            Predicted rating (1-5 scale)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        # Check if user/item exists
        if user_id not in self.user_id_map or item_id not in self.item_id_map:
            return 3.0  # Default rating

        # Map to internal indices
        user_idx = self.user_id_map[user_id]
        item_idx = self.item_id_map[item_id]

        # Predict
        self.model.eval()
        with torch.no_grad():
            user_tensor = torch.LongTensor([user_idx]).to(self.device)
            item_tensor = torch.LongTensor([item_idx]).to(self.device)
            prediction = self.model(user_tensor, item_tensor)

        # Denormalize to 1-5 scale
        rating = prediction.item() * 4 + 1

        return float(rating)

    def recommend(self, user_id: int, top_k: int = 10, exclude_rated: bool = True) -> List[Tuple[int, float]]:
        """
        Recommend top-K items for a user

        Args:
            user_id: External user ID
            top_k: Number of recommendations
            exclude_rated: Whether to exclude already rated items

        Returns:
            List of (item_id, predicted_rating) tuples
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        if user_id not in self.user_id_map:
            logger.warning(f"User {user_id} not found in training data")
            return []

        user_idx = self.user_id_map[user_id]

        # Get all items
        all_item_indices = list(range(len(self.item_id_map)))

        # Predict ratings for all items
        self.model.eval()
        predictions = []

        with torch.no_grad():
            user_tensor = torch.LongTensor([user_idx] * len(all_item_indices)).to(self.device)
            item_tensor = torch.LongTensor(all_item_indices).to(self.device)

            batch_predictions = self.model(user_tensor, item_tensor)
            predictions = batch_predictions.cpu().numpy()

        # Denormalize
        predictions = predictions * 4 + 1

        # Create recommendation list
        recommendations = []
        for item_idx, pred_rating in enumerate(predictions):
            item_id = self.reverse_item_map[item_idx]
            recommendations.append((int(item_id), float(pred_rating)))

        # Sort by predicted rating
        recommendations = sorted(recommendations, key=lambda x: x[1], reverse=True)

        # Return top K
        return recommendations[:top_k]

    def save(self, filepath: Path):
        """Save the model"""
        save_data = {
            'model_state_dict': self.model.state_dict(),
            'user_id_map': self.user_id_map,
            'item_id_map': self.item_id_map,
            'reverse_user_map': self.reverse_user_map,
            'reverse_item_map': self.reverse_item_map,
            'embedding_dim': self.embedding_dim,
            'hidden_layers': self.hidden_layers,
            'dropout': self.dropout,
            'courses_df': self.courses_df,
            'is_fitted': self.is_fitted
        }

        torch.save(save_data, filepath)
        logger.info(f"NCF model saved to {filepath}")

    def load(self, filepath: Path):
        """Load the model"""
        save_data = torch.load(filepath, map_location=self.device)

        self.user_id_map = save_data['user_id_map']
        self.item_id_map = save_data['item_id_map']
        self.reverse_user_map = save_data['reverse_user_map']
        self.reverse_item_map = save_data['reverse_item_map']
        self.embedding_dim = save_data['embedding_dim']
        self.hidden_layers = save_data['hidden_layers']
        self.dropout = save_data['dropout']
        self.courses_df = save_data['courses_df']
        self.is_fitted = save_data['is_fitted']

        # Recreate model
        self.model = NCFModel(
            num_users=len(self.user_id_map),
            num_items=len(self.item_id_map),
            embedding_dim=self.embedding_dim,
            hidden_layers=self.hidden_layers,
            dropout=self.dropout
        ).to(self.device)

        self.model.load_state_dict(save_data['model_state_dict'])
        self.model.eval()

        logger.info(f"NCF model loaded from {filepath}")
