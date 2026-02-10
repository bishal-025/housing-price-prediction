# 🏠 Housing Price Prediction & Clustering Application

A comprehensive, production-ready Streamlit application for housing price prediction using multiple machine learning algorithms and DBSCAN clustering for market segmentation analysis.

## 🎯 Features

### 1. **Data Exploration (EDA)**
- Interactive data overview with summary statistics
- Visualizations:
  - Price distribution histograms
  - Square footage vs. price scatter plots
  - Price by city/neighborhood box plots
  - Geographic distribution maps (Latitude/Longitude)

### 2. **Multi-Algorithm Price Prediction**
- **K-Nearest Neighbors (KNN)**: Distance-based regression with configurable neighbors
- **Linear Regression**: Baseline linear model
- **Ridge Regression**: Regularized linear regression
- **Random Forest**: Ensemble tree-based method
- **Gradient Boosting**: Advanced boosting algorithm
- **Support Vector Regressor (SVR)**: Kernel-based regression

### 3. **Model Evaluation**
- Comprehensive metrics: MAE, RMSE, R² score
- Predicted vs. actual visualizations
- Residual analysis
- Feature importance charts (for tree-based models)
- Side-by-side model comparison

### 4. **DBSCAN Clustering**
- Density-based clustering for housing market segmentation
- Configurable parameters (eps, min_samples)
- Geographic cluster visualization
- Cluster characteristics analysis
- Filter and explore properties by cluster

### 5. **Interactive Price Prediction**
- User-friendly form for property details input
- Real-time price predictions
- Comparison with similar properties
- Key factor analysis

## 📋 Data Requirements

The application expects a CSV file with the following columns:

### Required Columns for Modeling:
- `Price` (target variable) - float
- `City` - categorical
- `Year` - int
- `Bedrooms` - int
- `Bathrooms` - float/int
- `SqFt` - float/int
- `Property_Type` - categorical
- `Lot_Size_Acres` - float
- `Days_on_Market` - int
- `HOA_Fees` - float
- `Year_Built` - int
- `Renovated_Year` - int (nullable)
- `Garage_Size` - int
- `School_Rating` - float/int
- `Latitude` - float
- `Longitude` - float
- `Zip_Code` - categorical/string
- `Neighborhood` - categorical

### Excluded from Modeling (metadata):
- `Property_ID` - unique identifier
- `Seller_ID` - seller identifier
- `Agent_ID` - agent identifier
- `Street_Address` - text address
- `Description` - free text
- `Status` - optional (can be included/excluded)

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download
```bash
cd /Users/darshan/Desktop/hproj
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate

# On Windows:
# venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 📊 Usage Guide

### 1. **Load Data**
- **Option A**: Upload your CSV file using the sidebar file uploader
- **Option B**: Enable "Use demo data" checkbox to test with synthetic data

### 2. **Configure Settings** (Sidebar)
- **Target Variable**: Select the column to predict (default: `Price`)
- **Feature Selection**: Choose which features to use for modeling
- **Train-Test Split**: Adjust the test set size (default: 20%)

### 3. **Explore Data** (Tab 1: Data Overview)
- View dataset preview and statistics
- Analyze distributions and relationships
- Explore geographic patterns

### 4. **Train Models** (Tab 2: Model Training)

#### Single Model Training:
1. Select an algorithm from the dropdown
2. Adjust hyperparameters as needed
3. Click "🚀 Train Model"
4. View performance metrics and visualizations

#### Compare All Models:
1. Check "Train all models and compare"
2. Click "🚀 Train Model"
3. Review comparison table and charts

#### Hyperparameters by Algorithm:

**K-Nearest Neighbors:**
- `n_neighbors`: Number of neighbors (1-20)
- `weights`: 'uniform' or 'distance'
- `metric`: Distance metric

**Ridge Regression:**
- `alpha`: Regularization strength (0.01-10.0)

**Random Forest:**
- `n_estimators`: Number of trees (10-200)
- `max_depth`: Maximum tree depth (0=unlimited)

**Gradient Boosting:**
- `n_estimators`: Number of boosting stages (10-200)
- `learning_rate`: Learning rate (0.01-0.3)
- `max_depth`: Maximum tree depth (1-10)

**Support Vector Regressor:**
- `C`: Regularization parameter (0.1-10.0)

### 5. **Run Clustering** (Tab 3: Clustering)
1. Select features for clustering (e.g., Latitude, Longitude, Price, SqFt)
2. Adjust DBSCAN parameters:
   - `eps`: Neighborhood radius (0.1-5.0)
   - `min_samples`: Minimum cluster size (2-20)
3. Click "🔍 Run Clustering"
4. Explore cluster visualizations and characteristics

### 6. **Predict New Property Prices** (Tab 4: Price Prediction)
1. Select a trained model
2. Fill in property details
3. Click "🔮 Predict Price"
4. View prediction and comparison with similar properties

## 🔧 Technical Details

### Data Processing Pipeline
1. **Data Loading**: CSV upload or demo data generation
2. **Cleaning**: 
   - Duplicate removal
   - Missing value imputation (median for numeric, mode for categorical)
3. **Feature Engineering**:
   - Numeric features: StandardScaler normalization
   - Categorical features: One-hot encoding
4. **Train-Test Split**: Stratified split with random_state=42

### Model Pipeline
- Uses scikit-learn `Pipeline` and `ColumnTransformer`
- Ensures no data leakage between train and test sets
- Preprocessing steps are fitted only on training data

### Clustering Pipeline
- Separate preprocessing for unsupervised learning
- StandardScaler for feature normalization
- DBSCAN for density-based clustering
- Noise points labeled as -1

## 📈 Performance Tips

### For Better Predictions:
1. **Feature Selection**: Include relevant features, exclude IDs and text
2. **Data Quality**: More data generally improves predictions
3. **Hyperparameter Tuning**: Experiment with different values
4. **Model Selection**: Try all models and compare performance

### For Better Clustering:
1. **Feature Choice**: Use meaningful numeric features (location, price, size)
2. **Parameter Tuning**: 
   - Smaller `eps` → more clusters
   - Larger `min_samples` → fewer, denser clusters
3. **Scaling**: Features are automatically scaled

## 🐛 Troubleshooting

### Issue: "Module not found" error
**Solution**: Ensure all dependencies are installed
```bash
pip install -r requirements.txt
```

### Issue: Application won't start
**Solution**: Check Python version and port availability
```bash
python --version  # Should be 3.8+
streamlit run app.py --server.port 8502  # Try different port
```

### Issue: Poor model performance
**Solution**: 
- Check data quality and missing values
- Try different feature combinations
- Adjust hyperparameters
- Use more training data

### Issue: Clustering shows all noise
**Solution**: 
- Increase `eps` value
- Decrease `min_samples`
- Check feature scaling and data distribution

## 📦 Project Structure
```
hproj/
│
├── app.py                                    # Main Streamlit application
├── requirements.txt                          # Python dependencies
├── README.md                                 # This file
└── alabama_housing_10200_join_ready.csv     # Your dataset (optional)
```

## 🔒 Data Privacy
- All processing is done locally
- No data is sent to external servers
- Demo data is synthetically generated

## 📝 License
This project is provided as-is for educational and commercial use.

## 🤝 Contributing
Feel free to fork, modify, and enhance this application for your specific needs.

## 📧 Support
For issues or questions, please check the troubleshooting section or review the code comments in `app.py`.

---

**Built with ❤️ using Streamlit, scikit-learn, and Python**
