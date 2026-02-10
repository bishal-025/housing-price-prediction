"""
Housing Price Prediction Application
A comprehensive Streamlit app for:
- Exploratory Data Analysis
- Gradient boosting price prediction (LightGBM when available, otherwise sklearn HistGradientBoosting)
- Single property price prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover - fallback path
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LIGHTGBM = False
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Housing Price Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


# ==================== HELPER FUNCTIONS ====================

@st.cache_data
def create_demo_data():
    """Create a small synthetic dataset for demo purposes"""
    np.random.seed(42)
    n_samples = 100
    
    cities = ['Birmingham', 'Montgomery', 'Mobile', 'Huntsville', 'Tuscaloosa']
    property_types = ['Single Family', 'Condo', 'Townhouse', 'Multi-Family']
    statuses = ['Sold', 'Pending', 'Active']
    neighborhoods = ['Downtown', 'Suburban', 'Rural', 'Uptown', 'Lakefront']
    
    data = {
        'Property_ID': [f'PROP_{i:05d}' for i in range(n_samples)],
        'City': np.random.choice(cities, n_samples),
        'Year': np.random.randint(2020, 2026, n_samples),
        'Bedrooms': np.random.randint(1, 6, n_samples),
        'Bathrooms': np.random.choice([1, 1.5, 2, 2.5, 3, 3.5, 4], n_samples),
        'SqFt': np.random.randint(800, 4500, n_samples),
        'Property_Type': np.random.choice(property_types, n_samples),
        'Lot_Size_Acres': np.random.uniform(0.1, 2.5, n_samples).round(2),
        'Days_on_Market': np.random.randint(1, 180, n_samples),
        'Status': np.random.choice(statuses, n_samples),
        'HOA_Fees': np.random.uniform(0, 500, n_samples).round(2),
        'Year_Built': np.random.randint(1950, 2024, n_samples),
        'Renovated_Year': np.random.choice([np.nan] + list(range(2000, 2024)), n_samples),
        'Garage_Size': np.random.randint(0, 4, n_samples),
        'School_Rating': np.random.randint(1, 11, n_samples),
        'Seller_ID': [f'SELLER_{i:04d}' for i in np.random.randint(1, 50, n_samples)],
        'Agent_ID': [f'AGENT_{i:03d}' for i in np.random.randint(1, 20, n_samples)],
        'Latitude': np.random.uniform(30.5, 35.0, n_samples).round(4),
        'Longitude': np.random.uniform(-88.5, -85.0, n_samples).round(4),
        'Zip_Code': [f'{z:05d}' for z in np.random.randint(35000, 36999, n_samples)],
        'Neighborhood': np.random.choice(neighborhoods, n_samples),
        'Street_Address': [f'{np.random.randint(100, 9999)} Main St' for _ in range(n_samples)],
        'Description': ['Beautiful home' for _ in range(n_samples)]
    }
    
    df = pd.DataFrame(data)
    
    # Generate realistic price based on features
    base_price = 100000
    df['Price'] = (
        base_price +
        df['SqFt'] * 100 +
        df['Bedrooms'] * 15000 +
        df['Bathrooms'] * 20000 +
        df['Lot_Size_Acres'] * 30000 +
        df['Garage_Size'] * 10000 +
        df['School_Rating'] * 8000 +
        np.random.normal(0, 20000, n_samples)
    )
    df['Price'] = df['Price'].clip(lower=50000).round(2)
    
    return df


@st.cache_data
def load_data(uploaded_file):
    """Load data from uploaded CSV file"""
    try:
        df = pd.read_csv(uploaded_file)
        return df, None
    except Exception as e:
        return None, str(e)


def clean_data(df):
    """Basic data cleaning"""
    # Create a copy
    df_clean = df.copy()
    
    # Drop duplicates
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    duplicates_removed = initial_rows - len(df_clean)
    
    # Store original missing counts
    missing_before = df_clean.isnull().sum().sum()
    
    # Handle missing values
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    
    # Fill numeric with median
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
    
    # Fill categorical with mode
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col].fillna(df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'Unknown', inplace=True)
    
    missing_after = df_clean.isnull().sum().sum()
    
    return df_clean, duplicates_removed, missing_before, missing_after


def get_feature_columns(df):
    """Define which columns to use as features and which to exclude"""
    exclude_cols = ['Property_ID', 'Seller_ID', 'Agent_ID', 'Street_Address', 'Description', 'Price']
    
    # Get all columns except excluded ones
    available_features = [col for col in df.columns if col not in exclude_cols]
    
    return available_features


def build_preprocessing_pipeline(X, categorical_features, numeric_features):
    """Build preprocessing pipeline with ColumnTransformer"""
    # Numeric transformer
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    # Categorical transformer
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )
    
    return preprocessor


MODEL_LABEL = "LightGBM Regression" if HAS_LIGHTGBM else "HistGradient Boosting"
MODEL_DISPLAY = "LightGBM Gradient Boosting" if HAS_LIGHTGBM else "Histogram Gradient Boosting (sklearn)"
MODEL_BUTTON = " Train LightGBM Model" if HAS_LIGHTGBM else " Train HistGradientBoost Model"


def get_gradient_model():
    """Return the gradient boosting model used throughout the app."""
    if HAS_LIGHTGBM:
        return LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
    return HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.05,
        max_depth=None,
        l2_regularization=0.1,
            random_state=42
        )


def train_model(X_train, X_test, y_train, y_test, preprocessor, model, model_name):
    """Train a model and return predictions and metrics"""
    # Create pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    # Train
    pipeline.fit(X_train, y_train)
    
    # Predict
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2 = r2_score(y_test, y_pred_test)
    
    train_r2 = r2_score(y_train, y_pred_train)
    
    metrics = {
        'Model': model_name,
        'MAE': mae,
        'RMSE': rmse,
        'R²': r2,
        'Train R²': train_r2
    }
    
    return pipeline, y_pred_test, metrics


# ==================== MAIN APP ====================

def main():
    # Title
    st.markdown('<p class="main-header"> Housing Price Prediction</p>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'trained_models' not in st.session_state:
        st.session_state.trained_models = {}
    
    # ==================== SIDEBAR ====================
    st.sidebar.title(" Configuration")
    
    # File upload
    st.sidebar.subheader(" Data Source")
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=['csv'])
    use_demo = st.sidebar.checkbox("Use demo data", value=(uploaded_file is None))
    
    # Load data
    if uploaded_file is not None:
        df, error = load_data(uploaded_file)
        if error:
            st.error(f"Error loading file: {error}")
            st.stop()
        st.sidebar.success(f" Loaded {len(df)} rows")
    elif use_demo:
        df = create_demo_data()
        st.sidebar.info(f" Using demo data ({len(df)} rows)")
    else:
        st.warning(" Please upload a CSV file or enable demo data")
        st.stop()
    
    # Clean data
    df_clean, _, _, _ = clean_data(df)
    
    # Target selection
    st.sidebar.subheader(" Target Variable")
    numeric_cols = [col for col in df_clean.columns if df_clean[col].dtype in [np.float64, np.int64]]
    
    if len(numeric_cols) == 0:
        st.error(" No numeric columns found in the dataset. Please check your data.")
        st.stop()
    
    # Find default index for Price column
    default_index = 0
    if 'Price' in numeric_cols:
        default_index = numeric_cols.index('Price')
    
    if 'Price' in numeric_cols:
        target_col = 'Price'
    else:
        target_col = numeric_cols[0]
    st.sidebar.markdown(f"**Target variable:** `{target_col}`")
    
    # Feature selection
    st.sidebar.subheader(" Feature Selection")
    available_features = get_feature_columns(df_clean)
    
    # Pre-select useful features
    default_features = [f for f in available_features if f in [
        'City', 'Year', 'Bedrooms', 'Bathrooms', 'SqFt', 'Property_Type',
        'Lot_Size_Acres', 'Days_on_Market', 'HOA_Fees', 'Year_Built',
        'Renovated_Year', 'Garage_Size', 'School_Rating', 'Latitude',
        'Longitude', 'Zip_Code', 'Neighborhood'
    ]]
    
    selected_features = st.sidebar.multiselect(
        "Select features for modeling",
        options=available_features,
        default=default_features
    )
    
    if len(selected_features) == 0:
        st.error("Please select at least one feature")
        st.stop()
    
    # Train-test split
    st.sidebar.subheader(" Train-Test Split")
    test_size = st.sidebar.slider("Test set size (%)", 10, 40, 20) / 100
    
    # Prepare data
    X = df_clean[selected_features]
    y = df_clean[target_col]
    
    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Build preprocessor
    preprocessor = build_preprocessing_pipeline(X, categorical_features, numeric_features)
    
    st.sidebar.subheader(f" {MODEL_DISPLAY}")
    if not HAS_LIGHTGBM:
        st.sidebar.warning("LightGBM not detected; using sklearn HistGradientBoosting instead.")
    train_button = st.sidebar.button(MODEL_BUTTON, type="primary")
    
    # ==================== MAIN CONTENT ====================
    
    # Create tabs
    tab_model, tab_prediction = st.tabs([
        f" {MODEL_DISPLAY}",
        " Price Prediction"
    ])
    
    # ==================== TAB: MODEL RESULTS ====================
    with tab_model:
        st.markdown(f'<p class="section-header">{MODEL_DISPLAY}</p>', unsafe_allow_html=True)
        
        if train_button:
            st.info(f" Training {MODEL_DISPLAY}...")
            
            model = get_gradient_model()
            pipeline, y_pred, metrics = train_model(
                X_train, X_test, y_train, y_test,
                preprocessor, model, MODEL_LABEL
            )

            st.session_state.trained_models = {
                MODEL_LABEL: {
                    'pipeline': pipeline,
                    'predictions': y_pred,
                    'y_test': y_test.to_numpy(),
                    'metrics': metrics
                }
            }

            st.success(f" {MODEL_DISPLAY} trained successfully!")
        
        model_info = st.session_state.trained_models.get(MODEL_LABEL)
        if not model_info:
            st.info(f"Click '{MODEL_BUTTON.strip()}' in the sidebar to build the model.")
        else:
            metrics = model_info['metrics']
            pipeline = model_info['pipeline']
            
            st.subheader(" Model Performance Summary")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Average Absolute Error", f"${metrics['MAE']:,.2f}")
            with col2:
                st.metric("Typical Error (RMSE)", f"${metrics['RMSE']:,.2f}")
            with col3:
                st.metric("Explained Variance (R²)", f"{metrics['R²']:.3f}")
            with col4:
                st.metric("Training Fit (R²)", f"{metrics['Train R²']:.3f}")
        
            st.subheader(" Prediction Analysis")
            y_pred = model_info['predictions']
            y_test_cached = model_info.get('y_test')
            if y_test_cached is not None and len(y_test_cached) == len(y_pred):
                y_test_plot = y_test_cached
            else:
                y_test_plot = y_test
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Predicted vs Actual**")
                fig_pred, ax_pred = plt.subplots(figsize=(8, 6))
                ax_pred.scatter(y_test_plot, y_pred, alpha=0.5)
                line_min = min(np.min(y_test_plot), np.min(y_pred))
                line_max = max(np.max(y_test_plot), np.max(y_pred))
                ax_pred.plot([line_min, line_max], [line_min, line_max], 'r--', lw=2)
                ax_pred.set_xlabel('Actual Price')
                ax_pred.set_ylabel('Predicted Price')
                ax_pred.set_title(f'{MODEL_LABEL}: Predicted vs Actual')
                st.pyplot(fig_pred)
            with col2:
                st.write("**Residual Plot**")
                residuals = np.array(y_test_plot) - y_pred
                fig_res, ax_res = plt.subplots(figsize=(8, 6))
                ax_res.scatter(y_pred, residuals, alpha=0.5)
                ax_res.axhline(y=0, color='r', linestyle='--', lw=2)
                ax_res.set_xlabel('Predicted Price')
                ax_res.set_ylabel('Residuals')
                ax_res.set_title('Residual Plot')
                st.pyplot(fig_res)
            
            st.markdown("---")
            st.subheader(" Property Profile Insights")
            
            profile_col1, profile_col2 = st.columns([1.2, 1])
            with profile_col1:
                def _format_property(idx):
                    row = df_clean.loc[idx]
                    parts = []
                    if 'Street_Address' in row:
                        parts.append(str(row['Street_Address']))
                    if 'City' in row:
                        parts.append(str(row['City']))
                    label = ", ".join(parts) if parts else f"Property #{idx}"
                    price_val = row.get(target_col, np.nan)
                    if not pd.isna(price_val):
                        label += f" • Actual ${price_val:,.0f}"
                    return label
                
                selected_property = st.selectbox(
                    "Choose a property to analyze",
                    options=df_clean.index,
                    format_func=_format_property
                )
                
                property_row = df_clean.loc[selected_property]
                feature_input = property_row[selected_features].to_frame().T
                predicted_price = float(pipeline.predict(feature_input)[0])
                actual_price = float(property_row.get(target_col, np.nan))
                diff = actual_price - predicted_price if not np.isnan(actual_price) else None
                pct_diff = (diff / predicted_price * 100) if diff is not None and predicted_price != 0 else None
                percentile = (df_clean[target_col] <= actual_price).mean() * 100 if not np.isnan(actual_price) else None
                price_per_sqft = None
                if 'SqFt' in property_row and property_row['SqFt'] not in [0, None]:
                    base_price = actual_price if not np.isnan(actual_price) else predicted_price
                    price_per_sqft = base_price / property_row['SqFt']
                
                insight_cols = st.columns(3)
                with insight_cols[0]:
                    st.metric("Predicted Price", f"${predicted_price:,.0f}")
                with insight_cols[1]:
                    st.metric("Actual Price", f"${actual_price:,.0f}" if not np.isnan(actual_price) else "N/A",
                              delta=f"{diff:+,.0f}" if diff is not None else None)
                with insight_cols[2]:
                    st.metric("Market Percentile",
                              f"{percentile:.1f}%" if percentile is not None else "N/A")
            
            with profile_col2:
                st.markdown("**Narrative Insight**")
                if diff is None or np.isnan(diff):
                    st.info("Actual price not available for this property. Displaying prediction details only.")
                else:
                    if diff > 0:
                        st.success(f"This listing is priced **${diff:,.0f} above** the model's expectation "
                                   f"({pct_diff:+.1f}%).")
                    elif diff < 0:
                        st.info(f"This listing is priced **${abs(diff):,.0f} below** expectations "
                                f"({pct_diff:+.1f}%), suggesting a potentially competitive offer.")
                    else:
                        st.info("This listing is right on target with the model's estimate.")
                if price_per_sqft is not None:
                    overall_ppsqft = (df_clean[target_col] / df_clean['SqFt'].replace(0, np.nan)).mean()
                    delta_pp = price_per_sqft - overall_ppsqft if not np.isnan(overall_ppsqft) else np.nan
                    st.metric("Price per SqFt",
                              f"${price_per_sqft:,.2f}",
                              delta=f"{delta_pp:+.2f} vs average" if not np.isnan(delta_pp) else None)
                else:
                    st.caption("SqFt data unavailable to compute price-per-square-foot.")
            
            st.markdown("**Property Details**")
            details_cols = selected_features + ([target_col] if target_col not in selected_features else [])
            st.dataframe(
                property_row[details_cols].to_frame(name='Value'),
                use_container_width=True
            )
    
    # ==================== TAB: PRICE PREDICTION ====================
    with tab_prediction:
        st.markdown('<p class="section-header">Price Prediction & Future Forecast</p>', unsafe_allow_html=True)
        
        if not st.session_state.trained_models:
            st.warning(" Please train a model first in the 'Model Training' tab.")
        else:
            # ========== SECTION 1: HISTORICAL TRENDS & FUTURE FORECAST ==========
            st.subheader(" Historical Trends & Future Forecast (2026-2027)")
            
            if 'Year' in df_clean.columns:
                # Calculate average price by year
                yearly_avg = df_clean.groupby('Year')[target_col].agg(['mean', 'median', 'count']).reset_index()
                yearly_avg.columns = ['Year', 'Average Price', 'Median Price', 'Count']
                
                # Generate future predictions for 2026 and 2027
                st.info(f"Forecasting uses the trained {MODEL_LABEL}.")
                if st.button(" Generate 2026-2027 Forecast", type="primary"):
                    st.info("Generating predictions for 2026 and 2027 using typical property characteristics...")
                    
                    # Get the trained pipeline
                    pipeline = st.session_state.trained_models[MODEL_LABEL]['pipeline']
                    
                    # Create typical property profiles for each future year
                    future_predictions = []
                    
                    for future_year in [2026, 2027]:
                        # Sample multiple property configurations
                        sample_size = min(100, len(df_clean))
                        sample_props = df_clean.sample(n=sample_size, random_state=42)
                        
                        # Create future data by taking sample properties and updating Year
                        future_data = sample_props[selected_features].copy()
                        if 'Year' in future_data.columns:
                            future_data['Year'] = future_year
                        
                        # Predict prices
                        try:
                            predictions = pipeline.predict(future_data)
                            # Filter out negative/unrealistic predictions
                            valid_predictions = predictions[(predictions > 0) & (predictions < 1000000)]
                            
                            if len(valid_predictions) > 0:
                                future_predictions.append({
                                    'Year': future_year,
                                    'Average Price': valid_predictions.mean(),
                                    'Median Price': np.median(valid_predictions),
                                    'Count': len(valid_predictions)
                                })
                        except:
                            st.warning(f"Could not generate valid predictions for {future_year}")
                    
                    # Combine historical and future data
                    if future_predictions:
                        future_df = pd.DataFrame(future_predictions)
                        combined_data = pd.concat([yearly_avg, future_df], ignore_index=True)
                        
                        # Create visualization
                        fig, ax = plt.subplots(figsize=(12, 6))
                        
                        # Plot historical data
                        historical = combined_data[combined_data['Year'] <= 2025]
                        future = combined_data[combined_data['Year'] > 2025]
                        
                        ax.plot(historical['Year'], historical['Average Price'], 
                               marker='o', linewidth=2, markersize=8, label='Historical Avg', color='#1f77b4')
                        ax.plot(historical['Year'], historical['Median Price'], 
                               marker='s', linewidth=2, markersize=8, label='Historical Median', color='#ff7f0e', linestyle='--')
                        
                        # Plot future predictions
                        if not future.empty:
                            ax.plot(future['Year'], future['Average Price'], 
                                   marker='o', linewidth=2, markersize=10, label='Forecast Avg (2026-2027)', 
                                   color='#2ca02c', linestyle=':')
                            ax.plot(future['Year'], future['Median Price'], 
                                   marker='s', linewidth=2, markersize=10, label='Forecast Median (2026-2027)', 
                                   color='#d62728', linestyle=':')
                        
                        ax.set_xlabel('Year', fontsize=12, fontweight='bold')
                        ax.set_ylabel('Price ($)', fontsize=12, fontweight='bold')
                        ax.set_title('Housing Price Trends: Historical Data & Future Forecast', fontsize=14, fontweight='bold')
                        ax.legend(loc='best')
                        ax.grid(True, alpha=0.3)
                        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
                        
                        st.pyplot(fig)
                        
                        # Show data table
                        st.subheader(" Year-by-Year Breakdown")
                        display_df = combined_data.copy()
                        display_df['Type'] = display_df['Year'].apply(lambda x: ' Historical' if x <= 2025 else ' Forecast')
                        display_df['Average Price'] = display_df['Average Price'].apply(lambda x: f"${x:,.2f}")
                        display_df['Median Price'] = display_df['Median Price'].apply(lambda x: f"${x:,.2f}")
                        
                        st.dataframe(display_df[['Year', 'Type', 'Average Price', 'Median Price', 'Count']], 
                                   use_container_width=True)
                        
                        # Show forecast insights
                        if not future.empty:
                            st.subheader(" Forecast Insights")
                            col1, col2, col3 = st.columns(3)
                            
                            last_historical = historical.iloc[-1]['Average Price']
                            future_2026 = future[future['Year'] == 2026]['Average Price'].values[0] if 2026 in future['Year'].values else None
                            future_2027 = future[future['Year'] == 2027]['Average Price'].values[0] if 2027 in future['Year'].values else None
                            
                            with col1:
                                st.metric("2025 Avg Price", f"${last_historical:,.0f}")
                            
                            with col2:
                                if future_2026:
                                    change = ((future_2026 - last_historical) / last_historical) * 100
                                    st.metric("2026 Forecast", f"${future_2026:,.0f}", f"{change:+.1f}%")
                            
                            with col3:
                                if future_2027:
                                    change = ((future_2027 - last_historical) / last_historical) * 100
                                    st.metric("2027 Forecast", f"${future_2027:,.0f}", f"{change:+.1f}%")
                    else:
                        st.error("Could not generate reliable forecasts. The model may not be suitable for time-based predictions.")
            
            st.markdown("---")
            
            # ========== ENHANCED VISUALIZATIONS ==========
            st.subheader(" Price Distribution Analysis")
            
            # Visualization row 1
            viz_col1, viz_col2 = st.columns(2)
            
            with viz_col1:
                # Price distribution by year
                st.markdown("**Price Distribution by Year**")
                fig, ax = plt.subplots(figsize=(8, 5))
                
                if 'Year' in df_clean.columns:
                    years = sorted(df_clean['Year'].unique())
                    box_data = [df_clean[df_clean['Year'] == year][target_col].values for year in years]
                    
                    bp = ax.boxplot(box_data, labels=years, patch_artist=True)
                    for patch in bp['boxes']:
                        patch.set_facecolor('#3498db')
                        patch.set_alpha(0.7)
                    
                    ax.set_xlabel('Year', fontsize=11, fontweight='bold')
                    ax.set_ylabel('Price ($)', fontsize=11, fontweight='bold')
                    ax.set_title('Price Distribution Across Years', fontsize=12, fontweight='bold')
                    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
                    ax.grid(True, alpha=0.3, axis='y')
                    plt.xticks(rotation=45)
                    
                    st.pyplot(fig)
                else:
                    st.info("Year column not available for this analysis")
            
            with viz_col2:
                # Price vs Size scatter plot
                st.markdown("**Price vs Property Size**")
                if 'SqFt' in df_clean.columns:
                    fig, ax = plt.subplots(figsize=(8, 5))
                    
                    scatter = ax.scatter(df_clean['SqFt'], df_clean[target_col], 
                                       alpha=0.5, c=df_clean.get('Year', 2023), 
                                       cmap='viridis', s=30)
                    
                    ax.set_xlabel('Square Feet', fontsize=11, fontweight='bold')
                    ax.set_ylabel('Price ($)', fontsize=11, fontweight='bold')
                    ax.set_title('Property Size vs Price', fontsize=12, fontweight='bold')
                    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
                    ax.grid(True, alpha=0.3)
                    
                    if 'Year' in df_clean.columns:
                        cbar = plt.colorbar(scatter, ax=ax)
                        cbar.set_label('Year', fontsize=10)
                    
                    st.pyplot(fig)
                else:
                    st.info("SqFt column not available for this analysis")
            
            st.markdown("---")
            
            # Visualization row 2
            viz_col3, viz_col4 = st.columns(2)
            
            with viz_col3:
                # Price by property type
                st.markdown("**Average Price by Property Type**")
                if 'Property_Type' in df_clean.columns:
                    fig, ax = plt.subplots(figsize=(8, 5))
                    
                    type_avg = df_clean.groupby('Property_Type')[target_col].mean().sort_values(ascending=True)
                    
                    bars = ax.barh(type_avg.index, type_avg.values, color='#2ecc71', alpha=0.8)
                    
                    ax.set_xlabel('Average Price ($)', fontsize=11, fontweight='bold')
                    ax.set_ylabel('Property Type', fontsize=11, fontweight='bold')
                    ax.set_title('Average Price by Property Type', fontsize=12, fontweight='bold')
                    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
                    ax.grid(True, alpha=0.3, axis='x')
                    
                    # Add value labels
                    for i, bar in enumerate(bars):
                        width = bar.get_width()
                        ax.text(width, bar.get_y() + bar.get_height()/2, 
                               f'${width/1000:.0f}K', 
                               ha='left', va='center', fontsize=9, fontweight='bold')
                    
                    st.pyplot(fig)
                else:
                    st.info("Property_Type column not available for this analysis")
            
            with viz_col4:
                # Price trend with moving average
                st.markdown("**Price Trend with Moving Average**")
                if 'Year' in df_clean.columns:
                    fig, ax = plt.subplots(figsize=(8, 5))
                    
                    yearly_data = df_clean.groupby('Year')[target_col].agg(['mean', 'std']).reset_index()
                    
                    ax.plot(yearly_data['Year'], yearly_data['mean'], 
                           marker='o', linewidth=2.5, markersize=8, 
                           label='Average Price', color='#e74c3c')
                    
                    # Add confidence band
                    ax.fill_between(yearly_data['Year'], 
                                   yearly_data['mean'] - yearly_data['std'], 
                                   yearly_data['mean'] + yearly_data['std'], 
                                   alpha=0.2, color='#e74c3c', label='±1 Std Dev')
                    
                    ax.set_xlabel('Year', fontsize=11, fontweight='bold')
                    ax.set_ylabel('Price ($)', fontsize=11, fontweight='bold')
                    ax.set_title('Price Trend with Variability', fontsize=12, fontweight='bold')
                    ax.legend(loc='best')
                    ax.grid(True, alpha=0.3)
                    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
                    
                    st.pyplot(fig)
                else:
                    st.info("Year column not available for this analysis")
            
            st.markdown("---")
            
            # Additional metrics section
            st.subheader(" Market Statistics Summary")
            
            stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
            
            with stat_col1:
                st.metric("Total Properties", f"{len(df_clean):,}")
                
            with stat_col2:
                price_growth = ((df_clean[df_clean['Year'] == df_clean['Year'].max()][target_col].mean() - 
                               df_clean[df_clean['Year'] == df_clean['Year'].min()][target_col].mean()) / 
                               df_clean[df_clean['Year'] == df_clean['Year'].min()][target_col].mean() * 100)
                st.metric("Overall Price Growth", f"{price_growth:.1f}%")
            
            with stat_col3:
                avg_dom = df_clean['Days_on_Market'].mean() if 'Days_on_Market' in df_clean.columns else 0
                st.metric("Avg Days on Market", f"{avg_dom:.0f}")
            
            with stat_col4:
                price_volatility = (df_clean[target_col].std() / df_clean[target_col].mean() * 100)
                st.metric("Price Volatility", f"{price_volatility:.1f}%")
            
# Run the app
if __name__ == "__main__":
    main()
