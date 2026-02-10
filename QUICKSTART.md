# Quick Start Guide 🚀

## Fastest Way to Run (macOS/Linux)

Simply run the provided script:

```bash
./run.sh
```

This will:
1. Create a virtual environment (if needed)
2. Install all dependencies
3. Start the Streamlit application

## Manual Start (All Platforms)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
streamlit run app.py
```

### 3. Open in Browser
Navigate to: `http://localhost:8501`

## First-Time Usage

### Option 1: Use Demo Data (Recommended for Testing)
1. Open the application
2. In the sidebar, check ✅ "Use demo data"
3. Explore all features with 100 synthetic properties

### Option 2: Upload Your CSV
1. In the sidebar, click "Browse files"
2. Upload your `alabama_housing_10200_join_ready.csv` file
3. The app will automatically load and clean the data

## Feature Walkthrough

### Step 1: Explore Data (Tab 1)
- View your dataset
- See summary statistics
- Explore visualizations
- Check geographic distribution

### Step 2: Train Models (Tab 2)

#### Quick Test - Single Model:
1. Select "K-Nearest Neighbors" (fastest)
2. Click "🚀 Train Model"
3. View results in ~2 seconds

#### Full Comparison:
1. Check ✅ "Train all models and compare"
2. Click "🚀 Train Model"
3. Wait ~10-30 seconds
4. Compare all 6 algorithms

### Step 3: Run Clustering (Tab 3)
1. Keep default features (Latitude, Longitude, Price, SqFt)
2. Use default parameters (eps=0.5, min_samples=5)
3. Click "🔍 Run Clustering"
4. Explore the clusters on the map

### Step 4: Predict Price (Tab 4)
1. Select your best-performing model
2. Enter property details (or use defaults)
3. Click "🔮 Predict Price"
4. See the predicted price instantly

## Example Workflow

```
1. Start App → Use demo data ✅
2. Tab 1 → Explore data
3. Tab 2 → Check "Train all models" → Train → See Random Forest performs best
4. Tab 3 → Run clustering → See 3-4 clusters
5. Tab 4 → Select "Random Forest" → Adjust values → Predict
```

## Tips for Best Results

### Model Training:
- **Start with**: Linear Regression or KNN (fast)
- **Best accuracy**: Random Forest or Gradient Boosting
- **For large datasets**: Use Linear/Ridge (faster)

### Hyperparameter Tuning:
- **KNN**: Try n_neighbors = 5, 10, 15
- **Random Forest**: More trees = better accuracy (but slower)
- **Gradient Boosting**: Lower learning_rate + more estimators = better

### Clustering:
- **Small eps (0.3-0.5)**: Many small clusters
- **Large eps (1.0-2.0)**: Few large clusters
- **Urban areas**: Try smaller eps
- **Rural areas**: Try larger eps

## Expected Performance

### With Demo Data (100 properties):
- **Training Time**: 1-5 seconds per model
- **R² Score**: 0.85-0.95 (excellent)
- **Clustering**: 2-4 clusters typically

### With Real Data (10,000+ properties):
- **Training Time**: 5-60 seconds depending on model
- **R² Score**: 0.70-0.90 (good to excellent)
- **Clustering**: 5-15 clusters depending on geography

## Troubleshooting

### App won't start?
```bash
# Try reinstalling
pip install --upgrade streamlit
streamlit run app.py
```

### Import errors?
```bash
# Reinstall all dependencies
pip install -r requirements.txt --force-reinstall
```

### Port already in use?
```bash
# Use a different port
streamlit run app.py --server.port 8502
```

### Slow performance?
- Reduce dataset size
- Use simpler models (Linear, KNN)
- Reduce n_estimators for tree models

## Keyboard Shortcuts

- **Ctrl+C**: Stop the application
- **R**: Rerun the app (in browser)
- **C**: Clear cache (in browser menu)

## Next Steps

1. ✅ Test with demo data
2. ✅ Upload your real dataset
3. ✅ Compare all models
4. ✅ Tune hyperparameters
5. ✅ Analyze clusters
6. ✅ Make predictions

---

**Need Help?** Check README.md for detailed documentation.
