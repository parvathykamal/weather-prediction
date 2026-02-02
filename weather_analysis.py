"""
Weather Data Analysis and Temperature Prediction
=================================================
This script analyzes historical weather data and predicts future temperatures
using Linear Regression.

Author: Student Project
Date: 2024
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# SECTION 1: DATA LOADING AND PREPROCESSING
# ============================================================================

def load_weather_data(filepath):
    """
    Load weather data from CSV file.
    
    Parameters:
        filepath (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded weather dataset
    """
    print("=" * 70)
    print("STEP 1: LOADING WEATHER DATA")
    print("=" * 70)
    
    try:
        # Load the CSV file
        df = pd.read_csv(filepath)
        print(f"✓ Data loaded successfully!")
        print(f"✓ Total records: {len(df)}")
        print(f"✓ Columns: {list(df.columns)}")
        return df
    
    except FileNotFoundError:
        print(f"✗ Error: File '{filepath}' not found.")
        return None
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return None


def preprocess_data(df):
    """
    Preprocess the weather dataset.
    
    Steps:
    1. Convert Date column to datetime format
    2. Handle missing values
    3. Sort data by date
    4. Reset index
    
    Parameters:
        df (pd.DataFrame): Raw weather data
        
    Returns:
        pd.DataFrame: Preprocessed data
    """
    print("\n" + "=" * 70)
    print("STEP 2: DATA PREPROCESSING")
    print("=" * 70)
    
    # Make a copy to avoid modifying original data
    df_clean = df.copy()
    
    # 1. Convert Date to datetime format
    print("\n1. Converting Date column to datetime format...")
    df_clean['Date'] = pd.to_datetime(df_clean['Date'])
    print("   ✓ Date conversion completed")
    
    # 2. Check for missing values
    print("\n2. Checking for missing values...")
    missing_values = df_clean.isnull().sum()
    print(f"\n{missing_values}")
    
    # Handle missing values - fill with forward fill then backward fill
    if missing_values.sum() > 0:
        print("\n   Handling missing values using forward fill method...")
        df_clean.fillna(method='ffill', inplace=True)
        df_clean.fillna(method='bfill', inplace=True)
        print("   ✓ Missing values handled")
    else:
        print("   ✓ No missing values found")
    
    # 3. Sort data by date
    print("\n3. Sorting data by date...")
    df_clean = df_clean.sort_values('Date')
    print("   ✓ Data sorted")
    
    # 4. Reset index
    df_clean.reset_index(drop=True, inplace=True)
    print("   ✓ Index reset")
    
    print("\n✓ Preprocessing completed successfully!")
    print(f"✓ Clean dataset shape: {df_clean.shape}")
    
    return df_clean


# ============================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

def perform_eda(df):
    """
    Perform Exploratory Data Analysis on weather data.
    
    Parameters:
        df (pd.DataFrame): Preprocessed weather data
    """
    print("\n" + "=" * 70)
    print("STEP 3: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)
    
    # Display basic information
    print("\n1. Dataset Information:")
    print("-" * 70)
    print(df.info())
    
    # Display first few rows
    print("\n2. First 5 Rows of Dataset:")
    print("-" * 70)
    print(df.head())
    
    # Display statistical summary
    print("\n3. Statistical Summary:")
    print("-" * 70)
    print(df.describe())
    
    # Date range
    print("\n4. Date Range:")
    print("-" * 70)
    print(f"   Start Date: {df['Date'].min()}")
    print(f"   End Date:   {df['Date'].max()}")
    print(f"   Duration:   {(df['Date'].max() - df['Date'].min()).days} days")
    
    # Temperature statistics
    print("\n5. Temperature Analysis:")
    print("-" * 70)
    if 'Min_Temp' in df.columns:
        print(f"   Minimum Temperature Range: {df['Min_Temp'].min():.2f}°C to {df['Min_Temp'].max():.2f}°C")
    if 'Max_Temp' in df.columns:
        print(f"   Maximum Temperature Range: {df['Max_Temp'].min():.2f}°C to {df['Max_Temp'].max():.2f}°C")
    if 'Avg_Temp' in df.columns:
        print(f"   Average Temperature Range: {df['Avg_Temp'].min():.2f}°C to {df['Avg_Temp'].max():.2f}°C")
        print(f"   Overall Mean Temperature:  {df['Avg_Temp'].mean():.2f}°C")


def plot_temperature_trends(df, save_path='temperature_trends.png'):
    """
    Plot historical temperature trends.
    
    Parameters:
        df (pd.DataFrame): Weather data
        save_path (str): Path to save the plot
    """
    print("\n" + "=" * 70)
    print("STEP 4: VISUALIZING TEMPERATURE TRENDS")
    print("=" * 70)
    
    plt.figure(figsize=(14, 8))
    
    # Plot Min, Max, and Avg temperatures
    if 'Min_Temp' in df.columns:
        plt.plot(df['Date'], df['Min_Temp'], label='Minimum Temperature', 
                alpha=0.7, linewidth=1.5, color='blue')
    
    if 'Max_Temp' in df.columns:
        plt.plot(df['Date'], df['Max_Temp'], label='Maximum Temperature', 
                alpha=0.7, linewidth=1.5, color='red')
    
    if 'Avg_Temp' in df.columns:
        plt.plot(df['Date'], df['Avg_Temp'], label='Average Temperature', 
                alpha=0.9, linewidth=2, color='green')
    
    plt.xlabel('Date', fontsize=12, fontweight='bold')
    plt.ylabel('Temperature (°C)', fontsize=12, fontweight='bold')
    plt.title('Historical Temperature Trends', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Temperature trend plot saved as '{save_path}'")
    
    plt.close()


# ============================================================================
# SECTION 3: FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """
    Create features for regression model.
    
    Convert date to numerical format:
    - Days since start date
    - Year, Month, Day features
    
    Parameters:
        df (pd.DataFrame): Weather data
        
    Returns:
        pd.DataFrame: Data with engineered features
    """
    print("\n" + "=" * 70)
    print("STEP 5: FEATURE ENGINEERING")
    print("=" * 70)
    
    df_features = df.copy()
    
    # 1. Calculate days since start date (numerical representation)
    print("\n1. Creating numerical date feature (days since start)...")
    start_date = df_features['Date'].min()
    df_features['Days_Since_Start'] = (df_features['Date'] - start_date).dt.days
    print("   ✓ Created 'Days_Since_Start' feature")
    
    # 2. Extract year, month, day
    print("\n2. Extracting date components...")
    df_features['Year'] = df_features['Date'].dt.year
    df_features['Month'] = df_features['Date'].dt.month
    df_features['Day'] = df_features['Date'].dt.day
    df_features['DayOfYear'] = df_features['Date'].dt.dayofyear
    print("   ✓ Created 'Year', 'Month', 'Day', 'DayOfYear' features")
    
    # 3. Create cyclical features for seasonality (optional advanced feature)
    print("\n3. Creating cyclical features for seasonality...")
    df_features['Month_Sin'] = np.sin(2 * np.pi * df_features['Month'] / 12)
    df_features['Month_Cos'] = np.cos(2 * np.pi * df_features['Month'] / 12)
    print("   ✓ Created 'Month_Sin', 'Month_Cos' features")
    
    print("\n✓ Feature engineering completed!")
    print(f"✓ Total features: {len(df_features.columns)}")
    
    return df_features


# ============================================================================
# SECTION 4: MODEL BUILDING AND TRAINING
# ============================================================================

def build_and_train_model(df, target_column='Avg_Temp'):
    """
    Build and train Linear Regression model.
    
    Parameters:
        df (pd.DataFrame): Data with engineered features
        target_column (str): Column to predict
        
    Returns:
        tuple: (model, X_train, X_test, y_train, y_test, metrics)
    """
    print("\n" + "=" * 70)
    print("STEP 6: MODEL BUILDING AND TRAINING")
    print("=" * 70)
    
    # Select features for the model
    feature_columns = ['Days_Since_Start', 'Month', 'DayOfYear', 
                      'Month_Sin', 'Month_Cos']
    
    # Check if target column exists
    if target_column not in df.columns:
        print(f"✗ Error: Target column '{target_column}' not found in dataset")
        return None
    
    print(f"\n1. Preparing data for modeling...")
    print(f"   Target variable: {target_column}")
    print(f"   Features: {feature_columns}")
    
    # Prepare feature matrix (X) and target vector (y)
    X = df[feature_columns]
    y = df[target_column]
    
    print(f"\n   ✓ Feature matrix shape: {X.shape}")
    print(f"   ✓ Target vector shape: {y.shape}")
    
    # Split data into training and testing sets (80% train, 20% test)
    print(f"\n2. Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    print(f"   ✓ Training set size: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"   ✓ Testing set size:  {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
    
    # Create and train the Linear Regression model
    print(f"\n3. Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("   ✓ Model training completed!")
    
    # Make predictions
    print(f"\n4. Making predictions on test set...")
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    print("   ✓ Predictions completed")
    
    # Evaluate model performance
    print(f"\n5. Evaluating model performance...")
    
    # Training metrics
    train_mse = mean_squared_error(y_train, y_pred_train)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_r2 = r2_score(y_train, y_pred_train)
    
    # Testing metrics
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_r2 = r2_score(y_test, y_pred_test)
    
    print("\n   TRAINING SET METRICS:")
    print("   " + "-" * 50)
    print(f"   Mean Squared Error (MSE):  {train_mse:.4f}")
    print(f"   Root Mean Squared Error:   {train_rmse:.4f}°C")
    print(f"   Mean Absolute Error (MAE): {train_mae:.4f}°C")
    print(f"   R² Score:                  {train_r2:.4f}")
    
    print("\n   TESTING SET METRICS:")
    print("   " + "-" * 50)
    print(f"   Mean Squared Error (MSE):  {test_mse:.4f}")
    print(f"   Root Mean Squared Error:   {test_rmse:.4f}°C")
    print(f"   Mean Absolute Error (MAE): {test_mae:.4f}°C")
    print(f"   R² Score:                  {test_r2:.4f}")
    
    # Model coefficients
    print("\n   MODEL COEFFICIENTS:")
    print("   " + "-" * 50)
    for feature, coef in zip(feature_columns, model.coef_):
        print(f"   {feature:20s}: {coef:10.6f}")
    print(f"   {'Intercept':20s}: {model.intercept_:10.6f}")
    
    metrics = {
        'train_mse': train_mse,
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'train_r2': train_r2,
        'test_mse': test_mse,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'y_pred_test': y_pred_test
    }
    
    return model, X_train, X_test, y_train, y_test, metrics


# ============================================================================
# SECTION 5: PREDICTION
# ============================================================================

def predict_temperature(model, df, future_date, target_column='Avg_Temp'):
    """
    Predict temperature for a future date.
    
    Parameters:
        model: Trained Linear Regression model
        df (pd.DataFrame): Original data with features
        future_date (str): Date to predict (format: 'YYYY-MM-DD')
        target_column (str): Temperature column being predicted
        
    Returns:
        float: Predicted temperature
    """
    print("\n" + "=" * 70)
    print("STEP 7: PREDICTING FUTURE TEMPERATURE")
    print("=" * 70)
    
    # Convert future date to datetime
    try:
        future_dt = pd.to_datetime(future_date)
    except:
        print(f"✗ Error: Invalid date format. Use 'YYYY-MM-DD'")
        return None
    
    print(f"\nPredicting temperature for: {future_dt.strftime('%Y-%m-%d')}")
    
    # Calculate features for the future date
    start_date = df['Date'].min()
    days_since_start = (future_dt - start_date).days
    month = future_dt.month
    day_of_year = future_dt.dayofyear
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)
    
    # Create feature array
    features = np.array([[days_since_start, month, day_of_year, month_sin, month_cos]])
    
    # Make prediction
    predicted_temp = model.predict(features)[0]
    
    print(f"\n✓ PREDICTED {target_column.replace('_', ' ').upper()}: {predicted_temp:.2f}°C")
    
    # Show feature values used
    print(f"\nFeatures used for prediction:")
    print(f"  Days since start: {days_since_start}")
    print(f"  Month:            {month}")
    print(f"  Day of year:      {day_of_year}")
    
    return predicted_temp


# ============================================================================
# SECTION 6: VISUALIZATION
# ============================================================================

def plot_actual_vs_predicted(y_test, y_pred, save_path='actual_vs_predicted.png'):
    """
    Plot actual vs predicted temperatures.
    
    Parameters:
        y_test: Actual temperatures
        y_pred: Predicted temperatures
        save_path (str): Path to save the plot
    """
    print("\n" + "=" * 70)
    print("STEP 8: VISUALIZING MODEL PERFORMANCE")
    print("=" * 70)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Time series comparison
    axes[0].plot(range(len(y_test)), y_test.values, 
                label='Actual Temperature', alpha=0.7, linewidth=2)
    axes[0].plot(range(len(y_pred)), y_pred, 
                label='Predicted Temperature', alpha=0.7, linewidth=2, linestyle='--')
    axes[0].set_xlabel('Test Sample Index', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Temperature (°C)', fontsize=11, fontweight='bold')
    axes[0].set_title('Actual vs Predicted Temperature (Test Set)', 
                     fontsize=12, fontweight='bold')
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Scatter plot with regression line
    axes[1].scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
    
    # Add perfect prediction line
    min_temp = min(y_test.min(), y_pred.min())
    max_temp = max(y_test.max(), y_pred.max())
    axes[1].plot([min_temp, max_temp], [min_temp, max_temp], 
                'r--', linewidth=2, label='Perfect Prediction')
    
    axes[1].set_xlabel('Actual Temperature (°C)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Predicted Temperature (°C)', fontsize=11, fontweight='bold')
    axes[1].set_title('Prediction Accuracy Scatter Plot', 
                     fontsize=12, fontweight='bold')
    axes[1].legend(loc='best')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Actual vs Predicted plot saved as '{save_path}'")
    
    plt.close()


# ============================================================================
# MAIN EXECUTION FUNCTION
# ============================================================================

def main(csv_file='weather_data.csv'):
    """
    Main function to run the complete weather analysis pipeline.
    
    Parameters:
        csv_file (str): Path to weather data CSV file
    """
    print("\n")
    print("*" * 70)
    print("*" + " " * 68 + "*")
    print("*" + "  WEATHER DATA ANALYSIS AND TEMPERATURE PREDICTION".center(68) + "*")
    print("*" + " " * 68 + "*")
    print("*" * 70)
    
    # Step 1: Load data
    df = load_weather_data(csv_file)
    if df is None:
        return
    
    # Step 2: Preprocess data
    df_clean = preprocess_data(df)
    
    # Step 3: Exploratory Data Analysis
    perform_eda(df_clean)
    
    # Step 4: Plot temperature trends
    plot_temperature_trends(df_clean)
    
    # Step 5: Engineer features
    df_features = engineer_features(df_clean)
    
    # Step 6: Build and train model
    result = build_and_train_model(df_features)
    if result is None:
        return
    
    model, X_train, X_test, y_train, y_test, metrics = result
    
    # Step 7: Predict future temperature
    # Example: Predict temperature 30 days from last date
    last_date = df_clean['Date'].max()
    future_date = (last_date + timedelta(days=30)).strftime('%Y-%m-%d')
    predict_temperature(model, df_features, future_date)
    
    # Step 8: Visualize results
    plot_actual_vs_predicted(y_test, metrics['y_pred_test'])
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"\n✓ All visualizations saved")
    print(f"✓ Model R² Score: {metrics['test_r2']:.4f}")
    print(f"✓ Model RMSE: {metrics['test_rmse']:.4f}°C")
    print("\nThank you for using Weather Analysis Tool!")
    print("=" * 70 + "\n")


# ============================================================================
# RUN THE PROGRAM
# ============================================================================

if __name__ == "__main__":
    # Run the main analysis
    main('weather_data.csv')
