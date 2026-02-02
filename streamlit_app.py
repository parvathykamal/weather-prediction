"""
Weather Analysis - Streamlit Web Interface
===========================================
Interactive web application for weather data analysis and prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Weather Analysis & Prediction",
    page_icon="🌤️",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 20px;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 class='main-header'>🌤️ Weather Data Analysis & Temperature Prediction</h1>", 
            unsafe_allow_html=True)
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📊 Navigation")
    page = st.radio("Select Page:", 
                    ["📁 Data Upload", 
                     "📈 Exploratory Analysis", 
                     "🤖 Model Training", 
                     "🔮 Predictions"])
    
    st.markdown("---")
    st.header("ℹ️ About")
    st.info("""
    This application analyzes historical weather data and predicts 
    future temperatures using Linear Regression.
    
    **Features:**
    - Data preprocessing
    - Exploratory data analysis
    - Temperature prediction
    - Model evaluation
    """)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None

# ============================================================================
# PAGE 1: DATA UPLOAD
# ============================================================================

if page == "📁 Data Upload":
    st.header("📁 Data Upload and Preprocessing")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Weather Data")
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.sort_values('Date').reset_index(drop=True)
                
                # Handle missing values
                df.fillna(method='ffill', inplace=True)
                df.fillna(method='bfill', inplace=True)
                
                st.session_state.data = df
                st.success("✅ Data loaded and preprocessed successfully!")
                
            except Exception as e:
                st.error(f"❌ Error loading file: {e}")
    
    with col2:
        st.subheader("Or Generate Sample Data")
        if st.button("Generate Sample Weather Data"):
            # Generate sample data
            np.random.seed(42)
            num_days = 1095  # 3 years
            start_date = pd.to_datetime('2021-01-01')
            dates = pd.date_range(start=start_date, periods=num_days, freq='D')
            
            # Generate temperatures with seasonal pattern
            day_of_year = dates.dayofyear
            seasonal = 12 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            trend = np.linspace(0, 2, num_days)
            noise = np.random.normal(0, 2, num_days)
            
            avg_temp = 20 + seasonal + trend + noise
            min_temp = avg_temp - np.random.uniform(3, 6, num_days)
            max_temp = avg_temp + np.random.uniform(3, 6, num_days)
            
            df = pd.DataFrame({
                'Date': dates,
                'Min_Temp': min_temp,
                'Max_Temp': max_temp,
                'Avg_Temp': avg_temp
            })
            
            st.session_state.data = df
            st.success("✅ Sample data generated successfully!")
    
    # Display data if available
    if st.session_state.data is not None:
        st.markdown("---")
        st.subheader("📊 Dataset Preview")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", len(st.session_state.data))
        col2.metric("Start Date", st.session_state.data['Date'].min().strftime('%Y-%m-%d'))
        col3.metric("End Date", st.session_state.data['Date'].max().strftime('%Y-%m-%d'))
        col4.metric("Duration (days)", (st.session_state.data['Date'].max() - 
                                       st.session_state.data['Date'].min()).days)
        
        st.dataframe(st.session_state.data.head(10), use_container_width=True)
        
        st.subheader("📈 Statistical Summary")
        st.dataframe(st.session_state.data.describe(), use_container_width=True)

# ============================================================================
# PAGE 2: EXPLORATORY ANALYSIS
# ============================================================================

elif page == "📈 Exploratory Analysis":
    st.header("📈 Exploratory Data Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload or generate data first!")
    else:
        df = st.session_state.data
        
        # Temperature trends
        st.subheader("🌡️ Temperature Trends Over Time")
        
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(df['Date'], df['Min_Temp'], label='Min Temperature', alpha=0.7, linewidth=1.5)
        ax.plot(df['Date'], df['Max_Temp'], label='Max Temperature', alpha=0.7, linewidth=1.5)
        ax.plot(df['Date'], df['Avg_Temp'], label='Avg Temperature', alpha=0.9, linewidth=2)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Temperature (°C)', fontsize=12)
        ax.set_title('Historical Temperature Trends', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Statistics by year
        st.subheader("📅 Yearly Temperature Statistics")
        
        df['Year'] = df['Date'].dt.year
        yearly_stats = df.groupby('Year').agg({
            'Avg_Temp': ['mean', 'min', 'max', 'std']
        }).round(2)
        
        st.dataframe(yearly_stats, use_container_width=True)
        
        # Monthly patterns
        st.subheader("📆 Monthly Temperature Patterns")
        
        df['Month'] = df['Date'].dt.month
        monthly_avg = df.groupby('Month')['Avg_Temp'].mean()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        ax.bar(months, monthly_avg.values, color='skyblue', edgecolor='black')
        ax.set_xlabel('Month', fontsize=12)
        ax.set_ylabel('Average Temperature (°C)', fontsize=12)
        ax.set_title('Average Temperature by Month', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Distribution
        st.subheader("📊 Temperature Distribution")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['Avg_Temp'], bins=50, color='coral', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Temperature (°C)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Temperature Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

# ============================================================================
# PAGE 3: MODEL TRAINING
# ============================================================================

elif page == "🤖 Model Training":
    st.header("🤖 Model Training & Evaluation")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload or generate data first!")
    else:
        df = st.session_state.data.copy()
        
        st.subheader("⚙️ Feature Engineering")
        
        # Engineer features
        start_date = df['Date'].min()
        df['Days_Since_Start'] = (df['Date'] - start_date).dt.days
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Day'] = df['Date'].dt.day
        df['DayOfYear'] = df['Date'].dt.dayofyear
        df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
        df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
        
        st.info("✅ Created features: Days_Since_Start, Year, Month, Day, DayOfYear, Month_Sin, Month_Cos")
        
        # Model configuration
        st.subheader("🔧 Model Configuration")
        
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
        with col2:
            target_col = st.selectbox("Target Variable", 
                                     ['Avg_Temp', 'Min_Temp', 'Max_Temp'])
        
        if st.button("🚀 Train Model", type="primary"):
            with st.spinner("Training model..."):
                # Prepare data
                feature_cols = ['Days_Since_Start', 'Month', 'DayOfYear', 
                              'Month_Sin', 'Month_Cos']
                X = df[feature_cols]
                y = df[target_col]
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, shuffle=False
                )
                
                # Train model
                model = LinearRegression()
                model.fit(X_train, y_train)
                
                # Predictions
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
                
                # Metrics
                train_r2 = r2_score(y_train, y_pred_train)
                train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
                test_r2 = r2_score(y_test, y_pred_test)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
                test_mae = mean_absolute_error(y_test, y_pred_test)
                
                # Store in session
                st.session_state.model = model
                st.session_state.metrics = {
                    'y_test': y_test,
                    'y_pred': y_pred_test,
                    'train_r2': train_r2,
                    'train_rmse': train_rmse,
                    'test_r2': test_r2,
                    'test_rmse': test_rmse,
                    'test_mae': test_mae,
                    'features': feature_cols,
                    'target': target_col,
                    'start_date': start_date
                }
                
                st.success("✅ Model trained successfully!")
        
        # Display results
        if st.session_state.metrics is not None:
            st.markdown("---")
            st.subheader("📊 Model Performance")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("R² Score (Test)", f"{st.session_state.metrics['test_r2']:.4f}")
            col2.metric("RMSE (Test)", f"{st.session_state.metrics['test_rmse']:.2f}°C")
            col3.metric("MAE (Test)", f"{st.session_state.metrics['test_mae']:.2f}°C")
            
            # Visualization
            st.subheader("📈 Actual vs Predicted")
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Time series
            y_test = st.session_state.metrics['y_test']
            y_pred = st.session_state.metrics['y_pred']
            
            axes[0].plot(range(len(y_test)), y_test.values, label='Actual', linewidth=2)
            axes[0].plot(range(len(y_pred)), y_pred, label='Predicted', 
                        linewidth=2, linestyle='--')
            axes[0].set_xlabel('Test Sample Index')
            axes[0].set_ylabel('Temperature (°C)')
            axes[0].set_title('Actual vs Predicted Temperature')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Scatter
            axes[1].scatter(y_test, y_pred, alpha=0.6)
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            axes[1].plot([min_val, max_val], [min_val, max_val], 
                        'r--', linewidth=2, label='Perfect Prediction')
            axes[1].set_xlabel('Actual Temperature (°C)')
            axes[1].set_ylabel('Predicted Temperature (°C)')
            axes[1].set_title('Prediction Accuracy')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)

# ============================================================================
# PAGE 4: PREDICTIONS
# ============================================================================

elif page == "🔮 Predictions":
    st.header("🔮 Temperature Predictions")
    
    if st.session_state.model is None:
        st.warning("⚠️ Please train the model first!")
    else:
        st.subheader("📅 Predict Temperature for a Specific Date")
        
        col1, col2 = st.columns(2)
        
        with col1:
            future_date = st.date_input("Select Date", 
                                       value=datetime.now() + timedelta(days=30))
        
        with col2:
            st.write("")  # Spacing
            st.write("")  # Spacing
            predict_btn = st.button("🔮 Predict Temperature", type="primary")
        
        if predict_btn:
            # Calculate features
            future_dt = pd.to_datetime(future_date)
            start_date = st.session_state.metrics['start_date']
            
            days_since_start = (future_dt - start_date).days
            month = future_dt.month
            day_of_year = future_dt.dayofyear
            month_sin = np.sin(2 * np.pi * month / 12)
            month_cos = np.cos(2 * np.pi * month / 12)
            
            # Create feature array
            features = np.array([[days_since_start, month, day_of_year, 
                                month_sin, month_cos]])
            
            # Predict
            predicted_temp = st.session_state.model.predict(features)[0]
            
            # Display result
            st.markdown("---")
            st.subheader("📊 Prediction Result")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Date", future_date.strftime('%Y-%m-%d'))
            col2.metric("Predicted Temperature", f"{predicted_temp:.2f}°C")
            col3.metric("Target Variable", st.session_state.metrics['target'])
            
            st.success(f"✅ Predicted {st.session_state.metrics['target'].replace('_', ' ')}: {predicted_temp:.2f}°C")
        
        # Bulk predictions
        st.markdown("---")
        st.subheader("📊 Future Temperature Forecast")
        
        days_ahead = st.slider("Forecast Days Ahead", 7, 90, 30)
        
        if st.button("📈 Generate Forecast"):
            # Generate future dates
            last_date = st.session_state.data['Date'].max()
            future_dates = pd.date_range(start=last_date + timedelta(days=1), 
                                        periods=days_ahead, freq='D')
            
            predictions = []
            start_date = st.session_state.metrics['start_date']
            
            for date in future_dates:
                days_since = (date - start_date).days
                month = date.month
                doy = date.dayofyear
                m_sin = np.sin(2 * np.pi * month / 12)
                m_cos = np.cos(2 * np.pi * month / 12)
                
                features = np.array([[days_since, month, doy, m_sin, m_cos]])
                pred_temp = st.session_state.model.predict(features)[0]
                predictions.append(pred_temp)
            
            # Create forecast dataframe
            forecast_df = pd.DataFrame({
                'Date': future_dates,
                'Predicted_Temp': predictions
            })
            
            # Plot
            fig, ax = plt.subplots(figsize=(14, 6))
            
            # Historical (last 90 days)
            hist_data = st.session_state.data.tail(90)
            ax.plot(hist_data['Date'], hist_data['Avg_Temp'], 
                   label='Historical', linewidth=2, color='blue')
            
            # Forecast
            ax.plot(forecast_df['Date'], forecast_df['Predicted_Temp'], 
                   label='Forecast', linewidth=2, color='red', linestyle='--')
            
            ax.axvline(x=last_date, color='green', linestyle=':', 
                      linewidth=2, label='Forecast Start')
            ax.set_xlabel('Date', fontsize=12)
            ax.set_ylabel('Temperature (°C)', fontsize=12)
            ax.set_title(f'{days_ahead}-Day Temperature Forecast', 
                        fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            
            # Show forecast table
            st.subheader("📋 Forecast Data")
            st.dataframe(forecast_df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>Weather Analysis & Prediction Tool | Built with Streamlit & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
