import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for i, dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            dropout_rate = 0.3 if i == 0 else 0.2
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class NeuralNetModel:
    def __init__(self, input_dim: int, hidden_dims: list[int] | None = None):
        if hidden_dims is None:
            hidden_dims = [64, 32]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _MLP(input_dim, hidden_dims).to(self.device)
        self._input_dim = input_dim

    def train(self, X: pd.DataFrame, y: pd.Series, epochs: int = 100) -> None:
        self.model.train()
        X_tensor = torch.tensor(X.values, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y.values, dtype=torch.float32, device=self.device)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        criterion = nn.BCELoss()

        for _ in range(epochs):
            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                output = self.model(X_batch)
                loss = criterion(output, y_batch)
                loss.backward()
                optimizer.step()

    def predict(self, X: pd.DataFrame) -> pd.Series:
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X.values, dtype=torch.float32, device=self.device)
            preds = self.model(X_tensor).cpu().numpy()
        return pd.Series(preds, index=X.index)
