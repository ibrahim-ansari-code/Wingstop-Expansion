import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

class ExpansionNeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_layers=[128, 64, 32], dropout_rate=0.3, activation='relu'):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            if activation == 'relu':
                layers.append(nn.ReLU())
            else:
                layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
        # init weights
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0)
    
    def forward(self, x):
        output = self.network(x)
        return output * 100

class ExpansionPredictor:
    def __init__(self, input_size=None, hidden_layers=[128, 64, 32], learning_rate=0.001, dropout_rate=0.3):
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        
        self.model = None
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.training_history = {'train_loss': [], 'val_loss': [], 'train_r2': [], 'val_r2': []}
        self.is_trained = False
    
    def _initialize_model(self, input_size):
        self.input_size = input_size
        self.model = ExpansionNeuralNetwork(input_size, self.hidden_layers, self.dropout_rate).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        
        print(f"Neural network initialized - {sum(p.numel() for p in self.model.parameters())} parameters")
        print(f"Device: {self.device}")
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=200, batch_size=32, early_stopping_patience=20, verbose=True):
        if self.model is None:
            self._initialize_model(X_train.shape[1])
        
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train.reshape(-1, 1)).to(self.device)
        
        use_validation = False
        if X_val is not None and y_val is not None:
            X_val_tensor = torch.FloatTensor(X_val).to(self.device)
            y_val_tensor = torch.FloatTensor(y_val.reshape(-1, 1)).to(self.device)
            use_validation = True
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            self.model.train()
            epoch_train_losses = []
            
            # Mini-batch training
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                epoch_train_losses.append(loss.item())
            
            # Calculate epoch metrics
            avg_train_loss = np.mean(epoch_train_losses)
            
            # Calculate R² for training
            self.model.eval()
            with torch.no_grad():
                train_pred = self.model(X_train_tensor).cpu().numpy()
                train_r2 = r2_score(y_train, train_pred)
            
            self.training_history['train_loss'].append(avg_train_loss)
            self.training_history['train_r2'].append(train_r2)
            
            # Validation
            if use_validation:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_tensor)
                    val_loss = self.criterion(val_outputs, y_val_tensor).item()
                    
                    val_pred = val_outputs.cpu().numpy()
                    val_r2 = r2_score(y_val, val_pred)
                
                self.training_history['val_loss'].append(val_loss)
                self.training_history['val_r2'].append(val_r2)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best model
                    self.best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1
                
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch+1}")
                    break
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}, "
                          f"Val Loss: {val_loss:.4f}, Train R²: {train_r2:.4f}, Val R²: {val_r2:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}, Train R²: {train_r2:.4f}")
        
        # Load best model if validation was used
        if use_validation and hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)
        
        self.is_trained = True
        
        if verbose:
            print("Training completed!")
        
        return self.training_history
    
    def predict(self, X):
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            predictions = self.model(X_tensor).cpu().numpy().flatten()
        return predictions
    
    def evaluate(self, X_test, y_test):
        predictions = self.predict(X_test)
        metrics = {
            'mse': mean_squared_error(y_test, predictions),
            'rmse': np.sqrt(mean_squared_error(y_test, predictions)),
            'mae': mean_absolute_error(y_test, predictions),
            'r2': r2_score(y_test, predictions),
            'mape': np.mean(np.abs((y_test - predictions) / y_test)) * 100
        }
        return metrics
    
    def get_country_rankings(self, X, country_names, top_k=20):
        if not self.is_trained:
            raise ValueError("Model must be trained before making recommendations")
        
        predictions = self.predict(X)
        rankings_df = pd.DataFrame({
            'country': country_names,
            'expansion_score': predictions,
            'rank': range(1, len(predictions) + 1)
        })
        
        rankings_df = rankings_df.sort_values('expansion_score', ascending=False).reset_index(drop=True)
        rankings_df['rank'] = range(1, len(rankings_df) + 1)
        
        rankings_df['category'] = pd.cut(
            rankings_df['expansion_score'],
            bins=[0, 40, 60, 80, 100],
            labels=['Low Priority', 'Medium Priority', 'High Priority', 'Prime Target']
        )
        
        return rankings_df.head(top_k)
    
    def save_model(self, filepath):
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_size': self.input_size,
                'hidden_layers': self.hidden_layers,
                'dropout_rate': self.dropout_rate
            },
            'training_history': self.training_history,
            'is_trained': self.is_trained
        }
        torch.save(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = torch.load(filepath, map_location=self.device)
        config = model_data['model_config']
        self._initialize_model(config['input_size'])
        
        self.model.load_state_dict(model_data['model_state_dict'])
        self.training_history = model_data['training_history']
        self.is_trained = model_data['is_trained']
        print(f"Model loaded from {filepath}")
    
    def get_feature_importance(self, X_sample, feature_names):
        if not self.is_trained:
            raise ValueError("Model must be trained before calculating feature importance")
        
        self.model.eval()
        X_tensor = torch.FloatTensor(X_sample).to(self.device)
        X_tensor.requires_grad_(True)
        
        output = self.model(X_tensor)
        gradients = torch.autograd.grad(
            outputs=output.sum(),
            inputs=X_tensor,
            create_graph=False,
            retain_graph=False
        )[0]
        
        importance_scores = torch.abs(gradients).mean(dim=0).detach().cpu().numpy()
        importance_scores = importance_scores / importance_scores.sum() * 100
        
        min_len = min(len(feature_names), len(importance_scores))
        feature_names = feature_names[:min_len]
        importance_scores = importance_scores[:min_len]
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False).reset_index(drop=True)
        
        return importance_df
