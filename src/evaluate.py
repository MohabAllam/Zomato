from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_validate
import joblib
import pandas as pd


# Load Model
model_pipeline = joblib.load('models/LGBM.pkl')

# Load Data
df = pd.read_parquet('Data/clean/cleaned_df.parquet')

# Split Data into X, Y
x = df.drop('success', axis= 1)
y = df['success']

cv = cross_validate(model_pipeline, x, y, scoring= 'accuracy', cv= 5, return_train_score = True, n_jobs = -1)

print('-' * 50)
print('Train Score :', round(cv['train_score'].mean(), 2) * 100)
print('Test Score :', round(cv['test_score'].mean(), 2) * 100)
print('Training Time :', round(cv['fit_time'].sum(), 2) * 100)
print('-' * 50)
