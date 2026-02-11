"""
Feature definitions for churn prediction model.

This file defines all entities, data sources, and feature views
for the churn prediction feature store.

Usage:
    Place this file in your Feast repo directory and run:
    $ feast apply
"""
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Int64, Float32

# =============================================================================
# ENTITIES
# =============================================================================

# Entity represents "what" the features are about
# In this case, features describe users
user = Entity(
    name="user_id",
    description="Unique identifier for a user",
    join_keys=["user_id"],
)

# =============================================================================
# DATA SOURCES
# =============================================================================

# FileSource points to where the feature data lives
# In production, this would typically be BigQuery, Snowflake, etc.
user_stats_source = FileSource(
    name="user_stats_source",
    path="data/user_stats.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# =============================================================================
# FEATURE VIEWS
# =============================================================================

# Feature View defines a group of related features
# This is the core abstraction in Feast
user_purchase_features = FeatureView(
    name="user_purchase_features",
    description="User purchase behavior features for churn prediction",
    entities=[user],
    ttl=timedelta(days=1),  # Features older than TTL are considered stale
    schema=[
        Field(
            name="days_since_last_purchase",
            dtype=Int64,
            description="Days since user's last purchase"
        ),
        Field(
            name="avg_purchase_amount_30d",
            dtype=Float32,
            description="Average purchase amount in last 30 days"
        ),
        Field(
            name="purchase_count_7d",
            dtype=Int64,
            description="Number of purchases in last 7 days"
        ),
        Field(
            name="purchase_count_30d",
            dtype=Int64,
            description="Number of purchases in last 30 days"
        ),
        Field(
            name="total_lifetime_value",
            dtype=Float32,
            description="Total customer lifetime value"
        ),
    ],
    source=user_stats_source,
    online=True,  # Enable materialization to online store
    tags={
        "team": "ml",
        "model": "churn_prediction",
        "owner": "data-team@retailpulse.com",
    },
)
