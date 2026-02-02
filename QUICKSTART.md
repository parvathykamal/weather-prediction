# 🚀 Quick Start Guide

Get your Weather Analysis project running in 3 simple steps!

## ⚡ Quick Setup

### Step 1: Install Python Packages

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```

### Step 2: Generate Sample Data

```bash
python generate_data.py
```

This creates `weather_data.csv` with 3 years of sample weather data.

### Step 3: Run the Analysis

**Option A: Command Line Script**
```bash
python weather_analysis.py
```

**Option B: Web Interface**
```bash
streamlit run streamlit_app.py
```

That's it! 🎉

---

## 📊 What You'll Get

### From Command Line Script:
- ✅ Complete data analysis printed to console
- ✅ `temperature_trends.png` - Historical temperature plot
- ✅ `actual_vs_predicted.png` - Model performance visualization
- ✅ Detailed statistics and metrics

### From Web Interface:
- 🌐 Interactive dashboard at `http://localhost:8501`
- 📊 Real-time data visualization
- 🎛️ Adjustable model parameters
- 🔮 Custom date predictions

---

## 💡 Quick Examples

### Predict Temperature for a Specific Date

Edit `weather_analysis.py` line 377:

```python
# Change this date to your desired prediction date
predict_temperature(model, df_features, '2024-06-15')
```

### Use Your Own Data

1. Prepare CSV with columns: `Date`, `Min_Temp`, `Max_Temp`, `Avg_Temp`
2. Save as `my_weather.csv`
3. Edit line 378 in `weather_analysis.py`:
   ```python
   main('my_weather.csv')
   ```

### Change Test Set Size

Edit line in the `build_and_train_model()` function:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3,  # Change from 0.2 to 0.3 for 30% test set
    random_state=42, shuffle=False
)
```

---

## 🎯 Expected Output

### Console Output Sample:
```
======================================================================
STEP 1: LOADING WEATHER DATA
======================================================================
✓ Data loaded successfully!
✓ Total records: 1095

======================================================================
STEP 2: DATA PREPROCESSING
======================================================================
✓ Preprocessing completed successfully!

... (analysis continues)

TESTING SET METRICS:
Mean Squared Error (MSE):  2.1234
Root Mean Squared Error:   1.4574°C
Mean Absolute Error (MAE): 1.1245°C
R² Score:                  0.9456
```

---

## 🔧 VS Code Setup

If using VS Code:

1. **Open Project Folder**
   - File → Open Folder → Select project directory

2. **Open Terminal**
   - Terminal → New Terminal (or Ctrl + `)

3. **Create Virtual Environment** (Optional but recommended)
   ```bash
   python -m venv venv
   ```

4. **Activate Virtual Environment**
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`

5. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

6. **Run the Project**
   ```bash
   python weather_analysis.py
   ```

---

## 📁 File Overview

| File | Purpose |
|------|---------|
| `weather_analysis.py` | Main analysis script (standalone) |
| `generate_data.py` | Creates sample weather data |
| `streamlit_app.py` | Interactive web interface |
| `requirements.txt` | List of required packages |

---

## ⚠️ Common Issues & Solutions

### Issue: "ModuleNotFoundError"
**Solution:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Issue: "weather_data.csv not found"
**Solution:**
```bash
python generate_data.py
```

### Issue: Streamlit won't start
**Solution:**
```bash
streamlit run streamlit_app.py --server.port 8502
```

### Issue: Date format errors
**Solution:** Ensure your CSV dates are in `YYYY-MM-DD` format

---

## 📊 Sample Data Format

Your `weather_data.csv` should look like:

```csv
Date,Min_Temp,Max_Temp,Avg_Temp
2021-01-01,12.45,24.32,18.39
2021-01-02,13.21,25.14,19.18
2021-01-03,11.89,23.56,17.73
...
```

---

## 🎨 Customization Tips

### 1. Change Temperature Units to Fahrenheit

Add this function to `weather_analysis.py`:

```python
def celsius_to_fahrenheit(celsius):
    return (celsius * 9/5) + 32

# Apply after loading data
df['Min_Temp'] = celsius_to_fahrenheit(df['Min_Temp'])
df['Max_Temp'] = celsius_to_fahrenheit(df['Max_Temp'])
df['Avg_Temp'] = celsius_to_fahrenheit(df['Avg_Temp'])
```

### 2. Generate More Data

In `generate_data.py`, change:

```python
generate_weather_data(num_days=1825)  # 5 years instead of 3
```

### 3. Add More Cities

Create multiple CSV files and run analysis for each:

```python
cities = ['new_york.csv', 'london.csv', 'tokyo.csv']
for city in cities:
    main(city)
```

---

## 📚 Next Steps

After running the basic analysis:

1. ✅ Review the generated plots
2. ✅ Check the model performance metrics
3. ✅ Try predicting different dates
4. ✅ Experiment with your own data
5. ✅ Explore the web interface

---

## 🎓 For Academic Submissions

**What to Submit:**
1. All Python scripts (`.py` files)
2. Sample data (`weather_data.csv`)
3. Generated plots (`temperature_trends.png`, `actual_vs_predicted.png`)
4. This README or QUICKSTART guide
5. Requirements file (`requirements.txt`)

**Tip:** Run the script once and take screenshots of:
- Console output showing metrics
- Generated visualizations
- Add these to your report!

---

## 💡 Pro Tips

1. **Save Your Output**: Redirect console output to file
   ```bash
   python weather_analysis.py > output.txt
   ```

2. **Generate Multiple Predictions**: Loop through dates
   ```python
   for days in range(1, 31):
       future = (last_date + timedelta(days=days)).strftime('%Y-%m-%d')
       predict_temperature(model, df_features, future)
   ```

3. **Export Results**: Add this to save predictions
   ```python
   results_df.to_csv('predictions.csv', index=False)
   ```

---

## ✨ You're Ready!

Everything you need is set up. Just run:

```bash
python weather_analysis.py
```

And watch the magic happen! 🌤️

For detailed documentation, see [README.md](README.md)

Happy analyzing! 📊🎉
