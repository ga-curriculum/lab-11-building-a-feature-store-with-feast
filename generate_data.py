"""
Generate sample user statistics data for Feast feature store lab.

Usage:
    python user_stats.py

Output:
    user_stats.parquet - Sample user purchase statistics
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def generate_user_stats(num_users: int = 100, days_back: int = 90) -> pd.DataFrame:
    """
    Generate synthetic user purchase statistics.
    
    Creates multiple snapshots per user to simulate feature updates over time.
    This allows Feast to perform point-in-time joins.
    
    Args:
        num_users: Number of unique users to generate
        days_back: Number of days of history to generate
    
    Returns:
        DataFrame with user statistics
    """
    np.random.seed(42)
    
    records = []
    base_date = datetime(2024, 1, 1)
    
    for user_id in range(1001, 1001 + num_users):
        # Generate multiple snapshots per user (simulating weekly updates)
        for day_offset in range(0, days_back, 7):
            event_ts = base_date + timedelta(days=day_offset)
            
            # Simulate feature values with some randomness
            # Days since purchase tends to increase if user is churning
            base_days = np.random.randint(1, 30)
            days_since_purchase = min(base_days + day_offset // 10, 90)
            
            # Purchase amounts vary by user
            user_base_amount = 20 + (user_id % 100) * 1.3
            avg_purchase = round(np.random.uniform(user_base_amount * 0.5, user_base_amount * 1.5), 2)
            
            # Purchase counts
            purchase_count_7d = max(0, np.random.poisson(3) - day_offset // 30)
            purchase_count_30d = max(0, np.random.poisson(10) - day_offset // 20)
            
            # Lifetime value grows over time
            total_ltv = round(np.random.uniform(100, 2000) + day_offset * 5, 2)
            
            records.append({
                "user_id": user_id,
                "event_timestamp": event_ts,
                "days_since_last_purchase": int(days_since_purchase),
                "avg_purchase_amount_30d": float(avg_purchase),
                "purchase_count_7d": int(purchase_count_7d),
                "purchase_count_30d": int(purchase_count_30d),
                "total_lifetime_value": float(total_ltv),
                "created_timestamp": event_ts,
            })
    
    df = pd.DataFrame(records)
    
    # Ensure correct dtypes
    df["user_id"] = df["user_id"].astype("int64")
    df["days_since_last_purchase"] = df["days_since_last_purchase"].astype("int64")
    df["purchase_count_7d"] = df["purchase_count_7d"].astype("int64")
    df["purchase_count_30d"] = df["purchase_count_30d"].astype("int64")
    
    return df


def generate_training_entities(num_samples: int = 50) -> pd.DataFrame:
    """
    Generate entity dataframe for training (users with churn labels).
    
    Args:
        num_samples: Number of training samples to generate
    
    Returns:
        DataFrame with user_id, event_timestamp, and churned label
    """
    np.random.seed(123)
    
    user_ids = np.random.randint(1001, 1101, size=num_samples)
    
    # Random dates in January-February 2024
    base_date = datetime(2024, 1, 15)
    event_timestamps = [
        base_date + timedelta(days=np.random.randint(0, 45))
        for _ in range(num_samples)
    ]
    
    # Labels (churned or not) - 30% churn rate
    churned = np.random.choice([0, 1], size=num_samples, p=[0.7, 0.3])
    
    return pd.DataFrame({
        "user_id": user_ids,
        "event_timestamp": event_timestamps,
        "churned": churned,
    })


if __name__ == "__main__":
    import os
    
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    
    print("Generating user statistics data...")
    
    # Generate and save user stats
    user_stats = generate_user_stats(num_users=100, days_back=90)
    user_stats.to_parquet("data/user_stats.parquet", index=False)
    
    print(f"\n✅ Generated {len(user_stats)} user stat records")
    print(f"   Users: {user_stats['user_id'].nunique()}")
    print(f"   Date range: {user_stats['event_timestamp'].min()} to {user_stats['event_timestamp'].max()}")
    
    # Show sample
    print("\nSample data:")
    print(user_stats.head(10).to_string())
    
    # Show statistics
    print("\nFeature statistics:")
    print(user_stats.describe())
    
    # Generate training entities (optional)
    print("\n" + "=" * 60)
    training_entities = generate_training_entities(num_samples=50)
    training_entities.to_parquet("data/training_entities.parquet", index=False)
    print(f"✅ Generated {len(training_entities)} training entities")
    print(f"   Churn rate: {training_entities['churned'].mean():.1%}")
