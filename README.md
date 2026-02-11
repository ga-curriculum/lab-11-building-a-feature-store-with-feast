# Lab 11: Building a Feature Store with Feast

**Duration:** 60 minutes  
**Format:** Hands-on Lab  
**Tools:** Feast, Python, Pandas

---

## Overview

In this lab, you will build a complete feature store using Feast that:
1. Defines **entities and feature views** for user purchase data
2. Registers features in the **Feast registry**
3. Retrieves **historical features** for model training
4. **Materializes** features to the online store
5. Serves **online features** for real-time prediction

By the end, you'll have a working feature store that ensures consistency between training and serving.

---

## Learning Objectives

By the end of this lab, you will be able to:

1. Initialize and configure a Feast project
2. Define entities and feature views
3. Register features with `feast apply`
4. Retrieve historical features with point-in-time joins
5. Materialize features to the online store
6. Serve features for real-time inference

---

## Scenario

You are building a **churn prediction system** for RetailPulse. Currently, data scientists compute features in Jupyter notebooks and engineers reimplement them in production APIs — leading to inconsistent results.

Your task: Create a feature store that provides a single source of truth for user purchase features, ensuring the model sees identical features in training and production.

---

## Part 0: Environment Setup (5 minutes)

### Step 1: Install Feast

```bash
pip install feast pandas pyarrow
```

### Step 2: Create Project Directory

```bash
mkdir -p ~/feast-lab
cd ~/feast-lab
```

### Step 3: Initialize Feast Project

```bash
feast init feature_repo
cd feature_repo
```

This creates:
```
feature_repo/
├── feature_store.yaml    # Feast configuration
├── example_repo.py       # Example feature definitions (we'll replace)
└── data/                 # Sample data directory
```

### Step 4: Verify Installation

```bash
feast version
# Output: Feast SDK Version: 0.x.x
```

---

## Part 1: Prepare Sample Data (10 minutes)

### Task 1.1: Create Data Generation Script

Create a file `generate_data.py` in the project root:

```python
"""Generate sample user statistics data for Feast."""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_user_stats(num_users: int = 100, days_back: int = 90) -> pd.DataFrame:
    """Generate synthetic user purchase statistics."""
    
    np.random.seed(42)
    
    records = []
    base_date = datetime(2024, 1, 1)
    
    for user_id in range(1001, 1001 + num_users):
        # Generate multiple snapshots per user (simulating daily updates)
        for day_offset in range(0, days_back, 7):  # Weekly snapshots
            event_ts = base_date + timedelta(days=day_offset)
            
            # Simulate feature values
            days_since_purchase = np.random.randint(1, 60)
            avg_purchase = round(np.random.uniform(20, 150), 2)
            purchase_count_7d = np.random.randint(0, 10)
            purchase_count_30d = np.random.randint(0, 30)
            total_ltv = round(np.random.uniform(100, 5000), 2)
            
            records.append({
                "user_id": user_id,
                "event_timestamp": event_ts,
                "days_since_last_purchase": days_since_purchase,
                "avg_purchase_amount_30d": avg_purchase,
                "purchase_count_7d": purchase_count_7d,
                "purchase_count_30d": purchase_count_30d,
                "total_lifetime_value": total_ltv,
                "created_timestamp": event_ts,
            })
    
    df = pd.DataFrame(records)
    return df


def generate_training_entities(num_samples: int = 50) -> pd.DataFrame:
    """Generate entity dataframe for training (users who churned)."""
    
    np.random.seed(123)
    
    user_ids = np.random.randint(1001, 1101, size=num_samples)
    
    # Random dates in January 2024
    base_date = datetime(2024, 1, 15)
    event_timestamps = [
        base_date + timedelta(days=np.random.randint(0, 30))
        for _ in range(num_samples)
    ]
    
    # Labels (churned or not)
    churned = np.random.choice([0, 1], size=num_samples, p=[0.7, 0.3])
    
    return pd.DataFrame({
        "user_id": user_ids,
        "event_timestamp": event_timestamps,
        "churned": churned,
    })


if __name__ == "__main__":
    # Generate and save data
    user_stats = generate_user_stats()
    user_stats.to_parquet("user_stats.parquet", index=False)
    print(f"Generated {len(user_stats)} user stat records")
    print(f"Users: {user_stats['user_id'].nunique()}")
    print(f"Date range: {user_stats['event_timestamp'].min()} to {user_stats['event_timestamp'].max()}")
    
    # Preview
    print("\nSample data:")
    print(user_stats.head())
```

### Task 1.2: Generate the Data

```bash
python generate_data.py
```

Verify the file exists:
```bash
ls -la data/
# Should show: user_stats.parquet
```

---

## Part 2: Define Feature Store Components (15 minutes)

### Task 2.1: Configure Feature Store

Edit `feature_store.yaml`:

```yaml
project: churn_prediction
registry: data/registry.db
provider: local
online_store:
  type: sqlite
  path: data/online_store.db
offline_store:
  type: file
entity_key_serialization_version: 2
```

### Task 2.2: Define Entities and Feature Views

Replace `example_repo.py` with `features.py`:

```python
"""
Feature definitions for churn prediction model.
"""
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Int64, Float32

# =============================================================================
# ENTITIES
# =============================================================================

user = Entity(
    name="user_id",
    description="Unique identifier for a user",
    join_keys=["user_id"],
)

# =============================================================================
# DATA SOURCES
# =============================================================================

user_stats_source = FileSource(
    name="user_stats_source",
    path="data/user_stats.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# =============================================================================
# FEATURE VIEWS
# =============================================================================

user_purchase_features = FeatureView(
    name="user_purchase_features",
    description="User purchase behavior features for churn prediction",
    entities=[user],
    ttl=timedelta(days=1),
    schema=[
        Field(name="days_since_last_purchase", dtype=Int64, description="Days since user's last purchase"),
        Field(name="avg_purchase_amount_30d", dtype=Float32, description="Average purchase amount in last 30 days"),
        Field(name="purchase_count_7d", dtype=Int64, description="Number of purchases in last 7 days"),
        Field(name="purchase_count_30d", dtype=Int64, description="Number of purchases in last 30 days"),
        Field(name="total_lifetime_value", dtype=Float32, description="Total customer lifetime value"),
    ],
    source=user_stats_source,
    online=True,
    tags={"team": "ml", "model": "churn"},
)
```

### Task 2.3: Apply Feature Definitions

```bash
feast apply
```

Expected output:
```
Applying changes for project churn_prediction
Created entity user_id
Created feature view user_purchase_features
```

### Task 2.4: Verify Registration

```bash
feast feature-views list
```

Expected output:
```
NAME                    ENTITIES    TYPE
user_purchase_features  {'user_id'} FeatureView
```

---

## Part 3: Retrieve Historical Features (15 minutes)

### Task 3.1: Create Training Script

Create `train_model.py`:

```python
"""
Train churn prediction model using Feast features.
"""
import pandas as pd
from datetime import datetime
from feast import FeatureStore

# Initialize feature store
store = FeatureStore(repo_path=".")

print("=" * 60)
print("CHURN PREDICTION MODEL TRAINING")
print("=" * 60)

# =============================================================================
# STEP 1: Create Entity DataFrame
# =============================================================================

# Users for training (with timestamps for point-in-time joins)
entity_df = pd.DataFrame({
    "user_id": [1001, 1005, 1010, 1015, 1020, 1025, 1030, 1035, 1040, 1045],
    "event_timestamp": [
        datetime(2024, 1, 15),
        datetime(2024, 1, 18),
        datetime(2024, 1, 20),
        datetime(2024, 1, 22),
        datetime(2024, 1, 25),
        datetime(2024, 1, 28),
        datetime(2024, 2, 1),
        datetime(2024, 2, 5),
        datetime(2024, 2, 10),
        datetime(2024, 2, 15),
    ],
    "churned": [1, 0, 1, 0, 1, 0, 0, 1, 0, 1],  # Labels
})

print(f"\nTraining samples: {len(entity_df)}")
print(f"Churn rate: {entity_df['churned'].mean():.1%}")

# =============================================================================
# STEP 2: Retrieve Historical Features
# =============================================================================

print("\nRetrieving historical features...")

training_data = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "user_purchase_features:days_since_last_purchase",
        "user_purchase_features:avg_purchase_amount_30d",
        "user_purchase_features:purchase_count_7d",
        "user_purchase_features:purchase_count_30d",
        "user_purchase_features:total_lifetime_value",
    ]
).to_df()

print(f"Training data shape: {training_data.shape}")
print("\nTraining data sample:")
print(training_data.head())

# =============================================================================
# STEP 3: Train Model (Simple Example)
# =============================================================================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Prepare features and labels
feature_cols = [
    "days_since_last_purchase",
    "avg_purchase_amount_30d",
    "purchase_count_7d",
    "purchase_count_30d",
    "total_lifetime_value",
]

# Handle any missing values
training_data = training_data.fillna(0)

X = training_data[feature_cols]
y = training_data["churned"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'=' * 60}")
print("MODEL EVALUATION")
print(f"{'=' * 60}")
print(f"Accuracy: {accuracy:.2%}")
print("\nFeature importance:")
for feat, imp in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feat}: {imp:.3f}")

print("\n✅ Model training complete using Feast historical features")
```

### Task 3.2: Run Training

```bash
python train_model.py
```

Expected output:
```
============================================================
CHURN PREDICTION MODEL TRAINING
============================================================

Training samples: 10
Churn rate: 50.0%

Retrieving historical features...
Training data shape: (10, 7)

Training data sample:
   user_id      event_timestamp  churned  days_since_last_purchase  ...
0     1001  2024-01-15 00:00:00        1                        42  ...
...

============================================================
MODEL EVALUATION
============================================================
Accuracy: XX.XX%

Feature importance:
  total_lifetime_value: 0.XXX
  ...

✅ Model training complete using Feast historical features
```

---

## Part 4: Materialize and Serve Online Features (10 minutes)

### Task 4.1: Materialize Features

Copy features from offline store (Parquet) to online store (SQLite):

```bash
feast materialize 2024-01-01 2024-03-31
```

Expected output:
```
Materializing 1 feature views to 2024-03-31 00:00:00+00:00 into the sqlite online store.

user_purchase_features from 2024-01-01 00:00:00+00:00 to 2024-03-31 00:00:00+00:00:
100%|██████████████████████████████████████| X/X [00:00<00:00, XXX.XX it/s]
```

### Task 4.2: Create Serving Script

Create `serve_prediction.py`:

```python
"""
Serve churn predictions using Feast online features.
"""
from feast import FeatureStore

# Initialize feature store
store = FeatureStore(repo_path=".")

def predict_churn(user_id: int) -> dict:
    """
    Get features and predict churn for a user.
    
    This simulates a real-time prediction API.
    """
    # Get online features (low latency)
    features = store.get_online_features(
        features=[
            "user_purchase_features:days_since_last_purchase",
            "user_purchase_features:avg_purchase_amount_30d",
            "user_purchase_features:purchase_count_7d",
            "user_purchase_features:total_lifetime_value",
        ],
        entity_rows=[{"user_id": user_id}]
    ).to_dict()
    
    # Extract values
    days_since = features.get("days_since_last_purchase", [None])[0]
    avg_amount = features.get("avg_purchase_amount_30d", [None])[0]
    purchase_count = features.get("purchase_count_7d", [None])[0]
    ltv = features.get("total_lifetime_value", [None])[0]
    
    # Simple rule-based prediction (replace with actual model)
    if days_since is None:
        churn_prob = 0.5  # Unknown user
    elif days_since > 30:
        churn_prob = 0.8
    elif days_since > 14:
        churn_prob = 0.4
    else:
        churn_prob = 0.1
    
    # Adjust based on engagement
    if purchase_count is not None and purchase_count > 3:
        churn_prob *= 0.7
    
    return {
        "user_id": user_id,
        "features": {
            "days_since_last_purchase": days_since,
            "avg_purchase_amount_30d": avg_amount,
            "purchase_count_7d": purchase_count,
            "total_lifetime_value": ltv,
        },
        "churn_probability": round(churn_prob, 3),
        "churn_risk": "HIGH" if churn_prob > 0.6 else "MEDIUM" if churn_prob > 0.3 else "LOW",
    }


if __name__ == "__main__":
    print("=" * 60)
    print("CHURN PREDICTION SERVICE")
    print("=" * 60)
    
    # Test predictions for multiple users
    test_users = [1001, 1010, 1020, 1050, 9999]  # 9999 doesn't exist
    
    for user_id in test_users:
        result = predict_churn(user_id)
        
        print(f"\nUser {result['user_id']}:")
        print(f"  Features: {result['features']}")
        print(f"  Churn probability: {result['churn_probability']:.1%}")
        print(f"  Risk level: {result['churn_risk']}")
```

### Task 4.3: Run Serving

```bash
python serve_prediction.py
```

Expected output:
```
============================================================
CHURN PREDICTION SERVICE
============================================================

User 1001:
  Features: {'days_since_last_purchase': 42, 'avg_purchase_amount_30d': 67.5, ...}
  Churn probability: 80.0%
  Risk level: HIGH

User 1010:
  Features: {...}
  Churn probability: XX.X%
  Risk level: MEDIUM
...
```

---

## Part 5: Verify Consistency (5 minutes)

### Task 5.1: Compare Training and Serving Features

Create `verify_consistency.py`:

```python
"""
Verify that training and serving features are consistent.
"""
import pandas as pd
from datetime import datetime
from feast import FeatureStore

store = FeatureStore(repo_path=".")

# User to check
user_id = 1001
event_timestamp = datetime(2024, 2, 15)

print("=" * 60)
print("FEATURE CONSISTENCY CHECK")
print("=" * 60)
print(f"User: {user_id}")
print(f"Timestamp: {event_timestamp}")

# =============================================================================
# Get Historical Features (Training)
# =============================================================================

entity_df = pd.DataFrame({
    "user_id": [user_id],
    "event_timestamp": [event_timestamp]
})

historical_features = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "user_purchase_features:days_since_last_purchase",
        "user_purchase_features:avg_purchase_amount_30d",
    ]
).to_df()

print("\nHistorical Features (Training):")
print(f"  days_since_last_purchase: {historical_features['days_since_last_purchase'].iloc[0]}")
print(f"  avg_purchase_amount_30d: {historical_features['avg_purchase_amount_30d'].iloc[0]}")

# =============================================================================
# Get Online Features (Serving)
# =============================================================================

online_features = store.get_online_features(
    features=[
        "user_purchase_features:days_since_last_purchase",
        "user_purchase_features:avg_purchase_amount_30d",
    ],
    entity_rows=[{"user_id": user_id}]
).to_dict()

print("\nOnline Features (Serving):")
print(f"  days_since_last_purchase: {online_features['days_since_last_purchase'][0]}")
print(f"  avg_purchase_amount_30d: {online_features['avg_purchase_amount_30d'][0]}")

# =============================================================================
# Compare
# =============================================================================

# Note: Online features are the LATEST values, historical are point-in-time
# For exact comparison, historical timestamp should match materialization time

print("\n" + "=" * 60)
print("KEY INSIGHT:")
print("=" * 60)
print("Historical features use POINT-IN-TIME values (as of event_timestamp)")
print("Online features use LATEST materialized values")
print("Both use the SAME feature definition from Feast!")
print("This prevents training-serving skew.")
```

### Task 5.2: Run Verification

```bash
python verify_consistency.py
```

---

## Stretch Goals (Optional)

### Stretch 1: Add On-Demand Features

Create computed features that run at request time:

```python
from feast import on_demand_feature_view

@on_demand_feature_view(
    sources=[user_purchase_features],
    schema=[Field(name="purchase_velocity", dtype=Float32)]
)
def user_purchase_velocity(features_df: pd.DataFrame) -> pd.DataFrame:
    features_df["purchase_velocity"] = (
        features_df["purchase_count_30d"] / 30.0
    )
    return features_df
```

### Stretch 2: Feature Validation

Add data quality checks:

```python
def validate_features(features: dict) -> bool:
    """Validate feature values are within expected ranges."""
    days_since = features.get("days_since_last_purchase")
    
    if days_since is not None and (days_since < 0 or days_since > 365):
        return False
    
    return True
```

### Stretch 3: Feature Monitoring

Track feature statistics over time:

```python
import logging

def log_feature_stats(features: dict, user_id: int):
    """Log feature statistics for monitoring."""
    logging.info(f"user={user_id} days_since={features.get('days_since_last_purchase')}")
```

---

## Submission Checklist

Before completing the lab, verify:

- [ ] Feast project initialized
- [ ] Sample data generated (Parquet)
- [ ] Entity and feature view defined
- [ ] `feast apply` successful
- [ ] Historical features retrieved for training
- [ ] Features materialized to online store
- [ ] Online features served for prediction
- [ ] Consistency verified between training/serving

---

## Key Concepts Applied

| Concept | Where Applied |
|---------|---------------|
| Entity | `user_id` join key |
| Feature View | `user_purchase_features` |
| Data Source | `FileSource` (Parquet) |
| Offline Store | `get_historical_features()` |
| Online Store | `get_online_features()` |
| Materialization | `feast materialize` |
| Point-in-time | `event_timestamp` in entity_df |

---

## Cleanup

```bash
# Remove generated files
rm -rf data/registry.db data/online_store.db
rm -rf data/user_stats.parquet
```
