from lightgbm import LGBMClassifier
import pandas as pd
from sklearn.pipeline import Pipeline
from preprocessing import preprocessing_pipeline
import joblib

def train_model():

    # Load Data
    df = pd.read_parquet('Data/clean/cleaned_df.parquet')

    # Split Data into Input Features and Target Feature
    x = df.drop('success', axis= 1)
    y = df['success']

    # Create Model Pipeline
    preprocessing = preprocessing_pipeline()
    model_pipeline = Pipeline(steps= [ ('Preprocessing', preprocessing), ('Model', LGBMClassifier(learning_rate = 0.01,
                                                                                          max_depth = 15,
                                                                                          n_estimators = 500,
                                                                                          num_leaves = 20)) ])
    
    # Fit Model
    model_pipeline.fit(x, y)
    print('Training is Done')

    # Save Model
    joblib.dump(model_pipeline, 'models/LGBM.pkl')

    # Save Columns Names
    joblib.dump(x.columns.to_list(), 'metadata/inputs.pkl')

    # Save Unique Values Dictionary
    unique_values_dict = {}

    for col in x.columns:

        if col in ['rest_type', 'cuisines']:
            unique_values_dict[col] = x[col].explode().unique()
        else:
            unique_values_dict[col] = x[col].unique()

    joblib.dump(unique_values_dict, 'metadata/unique_values_dict.pkl')

if __name__ == '__main__':
    train_model()