"""
Data Validation Script
Run this to verify your CSV file is compatible with the Housing Price Prediction app
"""

import pandas as pd
import sys

def validate_csv(file_path):
    """Validate CSV file for housing prediction app"""
    
    print("=" * 60)
    print("🏠 Housing Price Prediction - Data Validation")
    print("=" * 60)
    print()
    
    # Required columns
    required_cols = ['Price']
    recommended_cols = [
        'City', 'Year', 'Bedrooms', 'Bathrooms', 'SqFt', 'Property_Type',
        'Lot_Size_Acres', 'Days_on_Market', 'HOA_Fees', 'Year_Built',
        'Renovated_Year', 'Garage_Size', 'School_Rating', 'Latitude',
        'Longitude', 'Zip_Code', 'Neighborhood'
    ]
    
    exclude_cols = ['Property_ID', 'Seller_ID', 'Agent_ID', 'Street_Address', 'Description']
    
    try:
        # Load data
        print(f"📂 Loading file: {file_path}")
        df = pd.read_csv(file_path)
        print(f"✅ File loaded successfully")
        print(f"   Rows: {len(df):,}")
        print(f"   Columns: {len(df.columns)}")
        print()
        
        # Check required columns
        print("🔍 Checking Required Columns:")
        missing_required = [col for col in required_cols if col not in df.columns]
        if missing_required:
            print(f"   ❌ Missing required columns: {missing_required}")
            return False
        else:
            print(f"   ✅ All required columns present")
        print()
        
        # Check recommended columns
        print("📋 Checking Recommended Columns:")
        present_recommended = [col for col in recommended_cols if col in df.columns]
        missing_recommended = [col for col in recommended_cols if col not in df.columns]
        
        print(f"   ✅ Present: {len(present_recommended)}/{len(recommended_cols)}")
        for col in present_recommended:
            print(f"      • {col}")
        
        if missing_recommended:
            print(f"   ⚠️  Missing (optional): {len(missing_recommended)}")
            for col in missing_recommended:
                print(f"      • {col}")
        print()
        
        # Check data quality
        print("🧹 Data Quality Check:")
        
        # Duplicates
        n_duplicates = df.duplicated().sum()
        if n_duplicates > 0:
            print(f"   ⚠️  Duplicate rows: {n_duplicates} ({n_duplicates/len(df)*100:.1f}%)")
        else:
            print(f"   ✅ No duplicate rows")
        
        # Missing values
        missing_counts = df.isnull().sum()
        cols_with_missing = missing_counts[missing_counts > 0]
        if len(cols_with_missing) > 0:
            print(f"   ⚠️  Columns with missing values: {len(cols_with_missing)}")
            for col, count in cols_with_missing.items():
                pct = count / len(df) * 100
                print(f"      • {col}: {count} ({pct:.1f}%)")
        else:
            print(f"   ✅ No missing values")
        print()
        
        # Check Price column
        print("💰 Target Variable (Price) Analysis:")
        if 'Price' in df.columns:
            price = df['Price']
            print(f"   Min: ${price.min():,.2f}")
            print(f"   Max: ${price.max():,.2f}")
            print(f"   Mean: ${price.mean():,.2f}")
            print(f"   Median: ${price.median():,.2f}")
            print(f"   Std Dev: ${price.std():,.2f}")
            
            if price.isnull().sum() > 0:
                print(f"   ⚠️  Missing values: {price.isnull().sum()}")
        print()
        
        # Check numeric vs categorical
        print("📊 Feature Types:")
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        print(f"   Numeric features: {len(numeric_cols)}")
        print(f"   Categorical features: {len(categorical_cols)}")
        print()
        
        # Final recommendation
        print("=" * 60)
        print("✅ VALIDATION COMPLETE")
        print("=" * 60)
        print()
        
        if missing_required:
            print("❌ Status: FAILED - Missing required columns")
            print("   The app will not work with this file.")
            return False
        elif len(present_recommended) < 10:
            print("⚠️  Status: PARTIAL - Many recommended columns missing")
            print("   The app will work but with limited features.")
            print("   Predictions may be less accurate.")
            return True
        else:
            print("✅ Status: PASSED - File is compatible!")
            print("   Ready to use with the Housing Price Prediction app.")
            return True
        
    except FileNotFoundError:
        print(f"❌ Error: File not found: {file_path}")
        return False
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False


if __name__ == "__main__":
    # Check if file path provided
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = "alabama_housing_10200_join_ready.csv"
    
    # Validate
    success = validate_csv(file_path)
    
    print()
    if success:
        print("🚀 Next steps:")
        print("   1. Run: streamlit run app.py")
        print("   2. Upload this CSV file in the sidebar")
        print("   3. Start exploring and predicting!")
    else:
        print("💡 What to do:")
        print("   1. Check the error messages above")
        print("   2. Fix the data file")
        print("   3. Run this validation script again")
    print()
    
    sys.exit(0 if success else 1)
