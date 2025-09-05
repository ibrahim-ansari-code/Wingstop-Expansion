import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

class DataPreprocessor:
    def __init__(self):
        self.scalers = {}
        self.feature_columns = []
        self.categorical_encoders = {}
        self.is_fitted = False
        
    def fit_transform(self, df, target_column='expansion_success_score'):
        y = df[target_column].values
        
        exclude_cols = ['country_code', 'country_name', target_column]
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols].copy()
        self.feature_columns = feature_cols
        
        # handle categorical stuff
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.categorical_encoders[col] = le
        
        X = X.fillna(X.median())
        X = self._engineer_features(X)
        X_scaled = self._scale_features(X)
        
        self.is_fitted = True
        return X_scaled, y
    
    def transform(self, df):
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming data")
        
        exclude_cols = ['country_code', 'country_name', 'expansion_success_score']
        feature_cols = [col for col in df.columns if col not in exclude_cols and col in self.feature_columns]
        
        X = df[feature_cols].copy()
        
        for col, encoder in self.categorical_encoders.items():
            if col in X.columns:
                X[col] = X[col].astype(str)
                mask = X[col].isin(encoder.classes_)
                X.loc[~mask, col] = encoder.classes_[0]
                X[col] = encoder.transform(X[col])
        
        X = X.fillna(X.median())
        X = self._engineer_features(X)
        X_scaled = self._scale_features(X, fit=False)
        return X_scaled
    
    def _engineer_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features that may be useful for the model.
        
        Args:
            X: Feature dataframe
            
        Returns:
            Dataframe with engineered features added
        """
        X = X.copy()
        
        # Economic strength composite
        if 'gdp_per_capita_usd' in X.columns and 'gdp_growth_rate' in X.columns:
            X['economic_strength'] = X['gdp_per_capita_usd'] * (1 + X['gdp_growth_rate'] / 100)
        
        # Market attractiveness score
        if all(col in X.columns for col in ['population_millions', 'disposable_income_per_capita']):
            X['market_size'] = X['population_millions'] * X['disposable_income_per_capita'] / 1000
        
        # Demographics favorability
        if all(col in X.columns for col in ['youth_population_percent', 'urban_population_percent']):
            X['demographic_favorability'] = (X['youth_population_percent'] + X['urban_population_percent']) / 2
        
        # Business environment score
        if all(col in X.columns for col in ['ease_of_doing_business_rank', 'corruption_perception_index']):
            # Invert rank so higher is better
            business_ease = 191 - X['ease_of_doing_business_rank']  # Assuming max rank is 190
            X['business_environment_score'] = (business_ease + X['corruption_perception_index']) / 2
        
        # Technology readiness
        if all(col in X.columns for col in ['internet_penetration_percent', 'mobile_phone_penetration_percent']):
            X['technology_readiness'] = (X['internet_penetration_percent'] + 
                                       np.minimum(X['mobile_phone_penetration_percent'], 100)) / 2
        
        # Competition pressure (inverse of competition intensity)
        if 'local_competition_intensity' in X.columns:
            X['market_opportunity'] = 1 / (1 + X['local_competition_intensity'])
        
        # Cultural alignment score
        if all(col in X.columns for col in ['western_food_acceptance_score', 'cultural_openness_score']):
            X['cultural_alignment'] = (X['western_food_acceptance_score'] + X['cultural_openness_score']) / 2
        
        return X
    
    def _scale_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """
        Scale features using appropriate scalers for different feature types.
        
        Args:
            X: Feature dataframe
            fit: Whether to fit the scalers (True) or use existing ones (False)
            
        Returns:
            Scaled feature matrix
        """
        X_scaled = X.copy()
        
        # Different scaling strategies for different feature types
        standard_scale_cols = [col for col in X.columns if any(keyword in col.lower() 
                              for keyword in ['score', 'rate', 'growth', 'stability'])]
        
        minmax_scale_cols = [col for col in X.columns if any(keyword in col.lower() 
                            for keyword in ['percent', 'penetration', 'index'])]
        
        robust_scale_cols = [col for col in X.columns if any(keyword in col.lower() 
                            for keyword in ['gdp', 'income', 'population', 'billions', 'millions'])]
        
        # Remaining columns use standard scaling
        remaining_cols = [col for col in X.columns if col not in standard_scale_cols + 
                         minmax_scale_cols + robust_scale_cols]
        
        if fit:
            # Standard scaling for scores and rates
            if standard_scale_cols:
                self.scalers['standard'] = StandardScaler()
                X_scaled[standard_scale_cols] = self.scalers['standard'].fit_transform(X[standard_scale_cols])
            
            # MinMax scaling for percentages
            if minmax_scale_cols:
                self.scalers['minmax'] = MinMaxScaler()
                X_scaled[minmax_scale_cols] = self.scalers['minmax'].fit_transform(X[minmax_scale_cols])
            
            # Robust scaling for economic indicators (handle outliers better)
            if robust_scale_cols:
                from sklearn.preprocessing import RobustScaler
                self.scalers['robust'] = RobustScaler()
                X_scaled[robust_scale_cols] = self.scalers['robust'].fit_transform(X[robust_scale_cols])
            
            # Standard scaling for remaining columns
            if remaining_cols:
                self.scalers['remaining'] = StandardScaler()
                X_scaled[remaining_cols] = self.scalers['remaining'].fit_transform(X[remaining_cols])
        else:
            # Transform using existing scalers
            if 'standard' in self.scalers and standard_scale_cols:
                X_scaled[standard_scale_cols] = self.scalers['standard'].transform(X[standard_scale_cols])
            
            if 'minmax' in self.scalers and minmax_scale_cols:
                X_scaled[minmax_scale_cols] = self.scalers['minmax'].transform(X[minmax_scale_cols])
            
            if 'robust' in self.scalers and robust_scale_cols:
                X_scaled[robust_scale_cols] = self.scalers['robust'].transform(X[robust_scale_cols])
            
            if 'remaining' in self.scalers and remaining_cols:
                X_scaled[remaining_cols] = self.scalers['remaining'].transform(X[remaining_cols])
        
        return X_scaled.values
    
    def prepare_train_test_split(self, X: np.ndarray, y: np.ndarray, 
                               test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into training and testing sets.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=None)
    
    def save_preprocessor(self, filepath: str):
        """Save the fitted preprocessor to disk."""
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted preprocessor")
        
        preprocessor_data = {
            'scalers': self.scalers,
            'feature_columns': self.feature_columns,
            'categorical_encoders': self.categorical_encoders,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(preprocessor_data, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str):
        """Load a fitted preprocessor from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessor file not found: {filepath}")
        
        preprocessor_data = joblib.load(filepath)
        self.scalers = preprocessor_data['scalers']
        self.feature_columns = preprocessor_data['feature_columns']
        self.categorical_encoders = preprocessor_data['categorical_encoders']
        self.is_fitted = preprocessor_data['is_fitted']
        print(f"Preprocessor loaded from {filepath}")
    
    def get_feature_names(self) -> List[str]:
        """Return the list of feature names after preprocessing."""
        return self.feature_columns
    
    def get_feature_statistics(self, X: pd.DataFrame) -> Dict:
        """
        Return statistics about the features for analysis and debugging.
        
        Args:
            X: Feature dataframe
            
        Returns:
            Dictionary with feature statistics
        """
        stats = {
            'n_features': len(X.columns),
            'feature_names': list(X.columns),
            'missing_values': X.isnull().sum().to_dict(),
            'data_types': X.dtypes.to_dict(),
            'numerical_summary': X.describe().to_dict(),
            'correlation_with_target': {}
        }
        
        return stats
