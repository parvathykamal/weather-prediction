# Weather Data Analysis and Temperature Prediction 🌤️

A comprehensive Python project for analyzing historical weather data and predicting future temperatures using Linear Regression. Perfect for academic submissions and learning time series analysis.

## 📋 Project Overview

This project demonstrates:
- **Data Preprocessing**: Loading, cleaning, and preparing weather data
- **Exploratory Data Analysis (EDA)**: Statistical analysis and visualization
- **Feature Engineering**: Converting dates to numerical features
- **Machine Learning**: Linear Regression for temperature prediction
- **Model Evaluation**: Performance metrics (MSE, RMSE, R², MAE)
- **Visualization**: Comprehensive plots and charts

## 🎯 Features

### Core Features (Python Script)
- ✅ Load weather data from CSV
- ✅ Handle missing values and data cleaning
- ✅ Comprehensive exploratory data analysis
- ✅ Feature engineering with time-based features
- ✅ Linear Regression model training
- ✅ Model evaluation with multiple metrics
- ✅ Temperature prediction for future dates
- ✅ Actual vs Predicted visualization

### Bonus Features (Streamlit Web App)
- 🌐 Interactive web interface
- 📊 Real-time data visualization
- 🔧 Adjustable model parameters
- 📈 Multi-day forecast generation
- 💾 Data upload functionality

## 📦 Requirements

### Python Version
- Python 3.8 or higher

### Required Libraries
```
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
streamlit==1.28.0  (optional, for web interface)
```

## 🚀 Installation

### Step 1: Clone or Download Project

Download all project files to your computer.

### Step 2: Install Dependencies

Open terminal/command prompt in the project directory:

```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```

### Step 3: Verify Installation

```bash
python -c "import pandas, numpy, sklearn, matplotlib; print('All packages installed successfully!')"
```

## 📊 Usage

### Option 1: Command Line (Python Script)

#### Generate Sample Data
```bash
python generate_data.py
```
This creates `weather_data.csv` with 3 years of synthetic weather data.

#### Run Analysis
```bash
python weather_analysis.py
```

This will:
1. Load the weather data
2. Preprocess and clean the data
3. Perform exploratory data analysis
4. Engineer features
5. Train Linear Regression model
6. Evaluate model performance
7. Make predictions
8. Generate visualizations

**Output Files:**
- `temperature_trends.png` - Historical temperature visualization
- `actual_vs_predicted.png` - Model performance visualization

### Option 2: Web Interface (Streamlit)

```bash
streamlit run streamlit_app.py
```

This opens an interactive web application at `http://localhost:8501`

**Web App Features:**
1. **Data Upload**: Upload your own CSV or generate sample data
2. **Exploratory Analysis**: Interactive charts and statistics
3. **Model Training**: Train and evaluate models with custom parameters
4. **Predictions**: Predict temperatures for specific dates or ranges

## 📁 Project Structure

```
weather-analysis-prediction/
│
├── weather_analysis.py      # Main analysis script (standalone)
├── generate_data.py          # Sample data generator
├── streamlit_app.py          # Web interface (optional)
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── QUICKSTART.md            # Quick setup guide
│
└── Output Files (generated):
    ├── weather_data.csv             # Sample weather data
    ├── temperature_trends.png       # Historical trends plot
    └── actual_vs_predicted.png      # Model performance plot
```

## 📈 Dataset Format

### Required CSV Format

Your CSV file should have the following columns:

```csv
Date,Min_Temp,Max_Temp,Avg_Temp
2021-01-01,12.5,22.3,17.4
2021-01-02,13.1,23.5,18.3
...
```

**Column Descriptions:**
- `Date`: Date in YYYY-MM-DD format
- `Min_Temp`: Minimum temperature (°C)
- `Max_Temp`: Maximum temperature (°C)
- `Avg_Temp`: Average temperature (°C)

### Using Your Own Data

1. Prepare your CSV file with the required columns
2. Replace `weather_data.csv` with your file
3. Update the filename in `weather_analysis.py` (line 378):
   ```python
   main('your_data.csv')
   ```

## 🧮 How It Works

### 1. Data Preprocessing

```python
# Convert date to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Handle missing values
df.fillna(method='ffill', inplace=True)

# Sort by date
df = df.sort_values('Date')
```

### 2. Feature Engineering

The model converts dates into numerical features:

- **Days_Since_Start**: Number of days from the first date
- **Month**: Month number (1-12)
- **DayOfYear**: Day of the year (1-365)
- **Month_Sin/Cos**: Cyclical encoding for seasonality

### 3. Model Training

```python
# Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
```

### 4. Prediction

```python
# Predict temperature for a future date
predicted_temp = model.predict(features)
```

## 📊 Performance Metrics

The model is evaluated using:

1. **Mean Squared Error (MSE)**: Average squared difference between actual and predicted
2. **Root Mean Squared Error (RMSE)**: Square root of MSE (same units as temperature)
3. **Mean Absolute Error (MAE)**: Average absolute difference
4. **R² Score**: Proportion of variance explained (0 to 1, higher is better)

**Example Output:**
```
TESTING SET METRICS:
Mean Squared Error (MSE):  2.3456
Root Mean Squared Error:   1.5315°C
Mean Absolute Error (MAE): 1.2145°C
R² Score:                  0.9234
```

## 🎨 Visualizations

### 1. Temperature Trends
Shows historical min, max, and average temperatures over time.

### 2. Actual vs Predicted
Compares model predictions with actual temperatures:
- Time series comparison
- Scatter plot with perfect prediction line

## 🔧 Customization

### Change Model Parameters

In `weather_analysis.py`, modify the train-test split:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,  # Change to 0.3 for 30% test set
    random_state=42
)
```

### Add More Features

Add new features in the `engineer_features()` function:

```python
# Example: Add day of week
df_features['DayOfWeek'] = df_features['Date'].dt.dayofweek

# Add to feature list
feature_columns = ['Days_Since_Start', 'Month', 'DayOfYear', 
                  'Month_Sin', 'Month_Cos', 'DayOfWeek']
```

### Change Target Variable

Predict Min or Max temperature instead of Average:

```python
result = build_and_train_model(df_features, target_column='Min_Temp')
```

## 📚 Learning Outcomes

This project teaches:

1. **Pandas**: Data manipulation and analysis
2. **NumPy**: Numerical computing
3. **Matplotlib**: Data visualization
4. **Scikit-learn**: Machine learning implementation
5. **Time Series**: Working with temporal data
6. **Regression**: Linear regression concepts
7. **Model Evaluation**: Understanding performance metrics

## 🎓 Academic Use

This project is suitable for:
- Data Science course assignments
- Machine Learning project submissions
- Time Series Analysis demonstrations
- Python programming coursework

**Code Quality:**
- ✅ Well-commented and documented
- ✅ Modular and reusable functions
- ✅ Clear variable naming
- ✅ Comprehensive error handling
- ✅ Professional output formatting

## 🐛 Troubleshooting

### Common Issues

**Issue 1: Module not found**
```bash
# Solution: Install missing package
pip install package_name
```

**Issue 2: CSV file not found**
```bash
# Solution: Generate sample data first
python generate_data.py
```

**Issue 3: Date parsing errors**
```
# Solution: Ensure dates are in YYYY-MM-DD format
```

**Issue 4: Streamlit won't start**
```bash
# Solution: Check if port 8501 is available
streamlit run streamlit_app.py --server.port 8502
```

## 📊 Sample Results

**Expected Model Performance:**
- R² Score: 0.90 - 0.95
- RMSE: 1.5 - 2.5°C
- MAE: 1.0 - 2.0°C

**Note**: Actual performance depends on data quality and patterns.

## 🔮 Future Enhancements

Potential improvements:
- [ ] Add more regression models (Random Forest, Gradient Boosting)
- [ ] Include humidity and precipitation prediction
- [ ] Implement ARIMA for better time series modeling
- [ ] Add weather classification (rainy/sunny/cloudy)
- [ ] Create a REST API for predictions
- [ ] Export predictions to CSV/Excel

## 📝 Citation

If using this project for academic purposes, please cite:

```
Weather Data Analysis and Temperature Prediction
Python-based regression model for temperature forecasting
2024
```

## 📧 Support

For issues or questions:
1. Check the Troubleshooting section
2. Review code comments
3. Consult documentation for:
   - Pandas: https://pandas.pydata.org/docs/
   - Scikit-learn: https://scikit-learn.org/stable/
   - Matplotlib: https://matplotlib.org/stable/contents.html
   - Streamlit: https://docs.streamlit.io

## ✨ Acknowledgments

This project uses:
- **Pandas** for data manipulation
- **NumPy** for numerical operations
- **Matplotlib & Seaborn** for visualization
- **Scikit-learn** for machine learning
- **Streamlit** for web interface

## 📄 License

This project is open-source and available for educational use.

---

**Happy Analyzing! 🌤️📊**

For quick setup, see [QUICKSTART.md](QUICKSTART.md)
