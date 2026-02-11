# Lab 11 Instructor Guide: Building a Feature Store with Feast

**Duration:** 60 minutes  
**Format:** Hands-on Lab

---

## Lab Overview

Students build a complete feature store using Feast for a churn prediction use case. They'll define features, retrieve historical data for training, materialize to online store, and serve features for real-time prediction — demonstrating the training-serving consistency that feature stores provide.

---

## Pre-Lab Checklist

### Requirements

- [ ] Python 3.8+
- [ ] `pip install feast pandas pyarrow scikit-learn`
- [ ] Write access to create directories

### Common Setup Issues

| Issue | Solution |
|-------|----------|
| `feast: command not found` | Ensure feast is installed: `pip install feast` |
| SQLite errors | Update SQLite or use different online store |
| Parquet import errors | Install pyarrow: `pip install pyarrow` |
| Registry permission errors | Check write permissions in data directory |

---

## Time Allocation

| Part | Duration | Focus |
|------|----------|-------|
| Part 0: Setup | 5 min | Install, initialize project |
| Part 1: Data Prep | 10 min | Generate sample data |
| Part 2: Define Features | 15 min | Entity, feature view, apply |
| Part 3: Historical Features | 15 min | Training data retrieval |
| Part 4: Online Features | 10 min | Materialize and serve |
| Part 5: Verification | 5 min | Consistency check |

---

## Part-by-Part Guidance

### Part 0: Setup (5 min)

**Key Points:**
- `feast init` creates project scaffold
- `feature_store.yaml` is the main config file
- Local provider uses file-based stores (no external services)

**If Students Have Issues:**
- Permission errors: Try different directory
- Old Feast version: Upgrade with `pip install --upgrade feast`

---

### Part 1: Data Prep (10 min)

**Key Points:**
- Sample data simulates user purchase statistics
- Multiple timestamps per user (weekly snapshots)
- This mimics how feature pipelines update data

**Teaching Moment:**
> "Notice we have multiple rows per user with different timestamps. This is how Feast does point-in-time joins — it finds the feature values AS OF each event timestamp."

---

### Part 2: Define Features (15 min)

**Key Points:**
- Entity = the "about what" (user_id)
- Feature View = versioned collection of features
- TTL = how long features stay valid
- `online=True` enables online serving

**Critical Teaching Moment:**
When applying features:
> "This single definition will be used for BOTH training and serving. That's the whole point — one definition, two environments, no skew."

**Common Mistakes:**
- Forgetting `event_timestamp` in data source
- Mismatched entity names between source and view

---

### Part 3: Historical Features (15 min)

**Key Points:**
- `entity_df` must have join key + `event_timestamp`
- Point-in-time join prevents data leakage
- Features retrieved as of each event timestamp

**Teaching Moment:**
> "See how we pass event_timestamp? Feast finds the feature values that would have been available AT THAT TIME. If we didn't do this, we'd be using future data to predict the past — data leakage."

**Discussion Prompt:**
> "What would happen if we just queried the latest feature values instead of point-in-time values?"

*Answer: Data leakage — model would see information it wouldn't have at prediction time.*

---

### Part 4: Online Features (10 min)

**Key Points:**
- Materialization copies offline → online
- Online store is optimized for low-latency lookups
- Same feature definition, different storage

**Teaching Moment:**
> "After materialization, the SAME features we used for training are now available for real-time serving. No reimplementation needed."

**If Materialization Fails:**
- Check date range includes data
- Verify Parquet file exists
- Check registry is properly applied

---

### Part 5: Verification (5 min)

**Key Points:**
- Historical features: point-in-time values
- Online features: latest materialized values
- Both use same definition — no skew

**Discussion Prompt:**
> "Why might historical and online features show different values for the same user?"

*Answer: Historical uses point-in-time (past snapshot), online uses latest (current snapshot). Different times, but same definition.*

---

## Common Student Questions

### Q: Why use Feast instead of just storing features in a database?
**A:** Databases don't provide: point-in-time joins, offline/online separation, versioning, or feature discovery. Feast automates the "feature plumbing."

### Q: Do I need Redis for online store?
**A:** No — SQLite works for development. Production typically uses Redis, DynamoDB, or similar for low latency.

### Q: How often should I materialize?
**A:** Depends on feature freshness requirements. Daily for batch features, continuous for streaming features.

### Q: Can I use BigQuery instead of Parquet files?
**A:** Yes! Feast supports BigQuery, Snowflake, Redshift as offline stores. Change `offline_store` in `feature_store.yaml`.

### Q: How do I update feature definitions?
**A:** Edit the feature view and run `feast apply` again. Feast tracks versions automatically.

---

## Assessment Criteria

| Criterion | Points | Description |
|-----------|--------|-------------|
| Setup Complete | 10 | Feast initialized, data generated |
| Features Defined | 20 | Entity and feature view created |
| Registry Applied | 15 | `feast apply` successful |
| Historical Features | 20 | Training data retrieved |
| Materialization | 15 | Online store populated |
| Online Serving | 15 | Features served for prediction |
| Verification | 5 | Consistency check completed |

**Total: 100 points**

---

## Wrap-Up Discussion (5 minutes)

After the lab, discuss:

1. **What problem does Feast solve?**
   - Expected: Training-serving skew, feature consistency

2. **How is point-in-time join different from a regular join?**
   - Expected: Uses event timestamp to get historical values, prevents data leakage

3. **When would you NOT need a feature store?**
   - Expected: Simple batch models, single team, no real-time serving

---

## Connection to Course

Set expectations:

> "You've now built the feature serving layer. Features flow from raw data → dbt transformations → Feast feature store → model training and serving. Next module covers Docker, where you'll containerize data jobs for deployment."

---

## Post-Lab Notes

- Students who finish early should try stretch goals
- Note any Feast version compatibility issues
- Collect feedback on data generation step (was it clear?)

---

## Resources for Instructors

- [Feast Documentation](https://docs.feast.dev/)
- [Feast Quickstart](https://docs.feast.dev/getting-started/quickstart)
- [Feast GitHub](https://github.com/feast-dev/feast)
