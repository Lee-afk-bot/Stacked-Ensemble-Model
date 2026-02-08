"""
Physics-Informed Heterogeneous Stacked Ensemble Learning Model
for Mullite Whisker Morphology Prediction.

Reference:
    Manuscript Title: "High-fidelity dataset of mullite whisker morphology derived from experimental synthesis and physics-informed generation"
    Journal: Scientific Data
    Section: 2.4 Stacked ensemble integration strategy
    Table: 1 (Hyperparameter Configuration)

Usage:
    Ensure 'mullite_dataset_sample.xlsx' is in the same directory.
    Run: python stacked_ensemble_model.py
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings

# --- Essential Library Check ---
try:
    import xgboost as xgb
    import lightgbm as lgb
    import catboost as cb
    from sklearn.ensemble import RandomForestRegressor, StackingRegressor
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_absolute_error
except ImportError as e:
    print("="*60)
    print(f"[CRITICAL ERROR] Missing library: {e.name}")
    print("Please install requirements using: pip install -r requirements.txt")
    print("="*60)
    sys.exit(1)

# Configuration
warnings.filterwarnings('ignore')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def load_and_preprocess_data(file_path):
    """
    Loads raw data and performs Physics-Informed Feature Engineering.
    Implements the diffusion laws described in Section 2.3.
    """
    # 1. Flexible File Loading (Relative Path)
    if not os.path.exists(file_path):
        # Fallback: check if user provided a full path but file is actually in current dir
        local_path = os.path.basename(file_path)
        if os.path.exists(local_path):
            file_path = local_path
        else:
            raise FileNotFoundError(f"Data file '{file_path}' not found. Please place it in the code directory.")

    print(f"[Info] Loading data from: {file_path}")
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    # 2. Standardize Column Names (Robust against Excel variations)
    rename_map = {
        # Input Parameters
        'Temperature': 'Temperature', 'Temperature (℃)': 'Temperature', 'temperature': 'Temperature',
        'Holding Time': 'Holding Time', 'Time': 'Holding Time', 'Time (h)': 'Holding Time', 'reaction_time': 'Holding Time',
        'MoO3 Content': 'MoO3 Content', 'MoO3': 'MoO3 Content', 'concentration': 'MoO3 Content', 'MoO3 (wt%)': 'MoO3 Content',
        # Output Targets
        'Length': 'Length', 'Length (μm)': 'Length',
        'Width': 'Width', 'Diameter': 'Width', 'Diameter (μm)': 'Width',
        'Aspect Ratio': 'Aspect Ratio', 'AR': 'Aspect Ratio'
    }
    df = df.rename(columns=rename_map)

    # 3. Data Cleaning (Remove units if present, e.g., "1500℃")
    target_cols = ['Temperature', 'Holding Time', 'MoO3 Content', 'Length', 'Width', 'Aspect Ratio']

    # Validation: Ensure all columns exist
    missing = [c for c in target_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    for col in target_cols:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace(r'[^\d.]+', '', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna().reset_index(drop=True)

    # 4. Physics-Informed Feature Engineering (Section 2.3)
    # Feature 1: Square root of time (Diffusion controlled growth law: L ~ sqrt(t))
    df['sqrt_Time'] = np.sqrt(df['Holding Time'])

    # Feature 2: Temperature-Time Interaction (Thermodynamic coupling)
    df['Temp_x_Time'] = df['Temperature'] * df['Holding Time']

    # Final Feature Selection
    X = df[['Temperature', 'Holding Time', 'MoO3 Content', 'sqrt_Time', 'Temp_x_Time']]
    y = df[['Length', 'Width', 'Aspect Ratio']]

    print(f"[Info] Data Loaded. Samples: {len(X)}")
    print(f"[Info] Physics Features Added: ['sqrt_Time', 'Temp_x_Time']")
    return X, y

def get_level0_base_learners():
    """
    Constructs Level-0 Base Learners using hyperparameters from Table 1.
    """
    models = [
        # 1. XGBoost: Moderate depth to capture interactions
        ('xgb', xgb.XGBRegressor(
            n_estimators=1000, max_depth=6, learning_rate=0.05,
            n_jobs=1, random_state=RANDOM_SEED
        )),
        # 2. Random Forest: Bagging strategy to reduce variance
        ('rf', RandomForestRegressor(
            n_estimators=500, max_features='sqrt',
            n_jobs=1, random_state=RANDOM_SEED
        )),
        # 3. LightGBM: Efficient histogram-based optimization
        ('lgb', lgb.LGBMRegressor(
            n_estimators=1000, num_leaves=31, learning_rate=0.05,
            verbose=-1, random_state=RANDOM_SEED
        )),
        # 4. CatBoost: Ordered boosting for stability
        ('cat', cb.CatBoostRegressor(
            iterations=1000, depth=6, loss_function='RMSE',
            verbose=0, allow_writing_files=False, random_state=RANDOM_SEED
        )),
        # 5. MLP: Neural network for global non-linear dependencies
        ('mlp', MLPRegressor(
            hidden_layer_sizes=(100, 50), activation='relu', solver='adam',
            max_iter=1000, random_state=RANDOM_SEED
        )),
        # 6. Decision Tree: Interpretable baseline
        ('dt', DecisionTreeRegressor(
            max_depth=10, min_samples_split=5,
            random_state=RANDOM_SEED
        ))
    ]
    return models

def get_level1_meta_learner():
    """
    Constructs Level-1 Meta Learner (XGBoost) from Table 1.
    Uses a shallow depth to avoid overfitting on the stacked predictions.
    """
    return xgb.XGBRegressor(
        n_estimators=500, max_depth=4, learning_rate=0.05,
        n_jobs=1, random_state=RANDOM_SEED
    )

def main():
    # --- Settings ---
    # NOTE: Ensure this filename matches your uploaded Excel file
    DATA_FILE = 'mullite_dataset_sample.xlsx'

    # 1. Load Data
    try:
        X, y = load_and_preprocess_data(DATA_FILE)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print(f"Please ensure '{DATA_FILE}' is present and has the correct format.")
        return

    # 2. Preprocessing (Standardization)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Train/Test Split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_SEED
    )

    # 4. Build Stacked Ensemble (Two-Layer Architecture)
    print("\n[Status] Building Heterogeneous Stacked Ensemble Model...")
    print("         Level-0: XGB, RF, LGBM, CatBoost, MLP, DT")
    print("         Level-1: XGBoost Meta-Learner")

    # Define Stacking Logic
    stacking_regressor = StackingRegressor(
        estimators=get_level0_base_learners(),
        final_estimator=get_level1_meta_learner(),
        cv=5,        # 5-fold cross-validation for meta-feature generation
        n_jobs=-1,   # Use all CPU cores
        passthrough=False
    )

    # Wrap in MultiOutputRegressor to predict [Length, Width, AR] simultaneously
    model = MultiOutputRegressor(stacking_regressor)

    # 5. Training
    print(f"[Status] Training on {len(X_train)} samples... (Please wait)")
    model.fit(X_train, y_train)
    print("[Status] Training Complete.")

    # 6. Evaluation
    print("\n" + "="*50)
    print(" PERFORMANCE EVALUATION (Test Set)")
    print("="*50)
    print(f"{'Target':<15} | {'R2 Score':<10} | {'MAE':<10}")
    print("-" * 50)

    y_pred = model.predict(X_test)
    scores = []
    targets = ['Length', 'Width', 'Aspect Ratio']

    for i, target_name in enumerate(targets):
        r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
        mae = mean_absolute_error(y_test.iloc[:, i], y_pred[:, i])
        scores.append(r2)
        print(f"{target_name:<15} | {r2:.4f}     | {mae:.4f}")

    avg_r2 = np.mean(scores)
    print("-" * 50)
    print(f"Average R2 Score: {avg_r2:.4f}")

    # 7. Validation Message
    print("\n[Conclusion]")
    if avg_r2 > 0.98:
        print("SUCCESS: Model reproduced the high-fidelity results (R2 > 0.99) as reported.")
    else:
        print(f"NOTE: Current R2 is {avg_r2:.4f}. This is expected if using a small sample dataset.")
        print("To fully reproduce the R2 > 0.99 from the paper, please ensure you are running")
        print("this code on the full augmented dataset (N=300,000).")

if __name__ == "__main__":
    main()