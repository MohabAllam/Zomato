from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from category_encoders import BinaryEncoder
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer

# MLB Class
class MultiLabelBinarizerTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.mlb = MultiLabelBinarizer()
    
    def fit(self, X, y=None):
        self.mlb.fit(X.iloc[:, 0])
        return self
    
    def transform(self, X):
        return self.mlb.transform(X.iloc[:, 0])
    
    def get_feature_names_out(self, input_features=None):
        return self.mlb.classes_

def preprocessing_pipeline():

    # Numerical Pipeline
    scaler = StandardScaler()
    num_pipeline = Pipeline(steps= [ ('Scaling', scaler) ])

    # OneHotEncoder Pipeline
    ohe = OneHotEncoder(drop= 'first', sparse_output= False)
    ohe_pipeline = Pipeline(steps= [ ('OHE', ohe) ])

    # BinaryEncoder Pipeline
    be = BinaryEncoder()
    be_pipeline = Pipeline(steps= [ ('BE',be) ])

    # Rest Type Pipeline
    mlb = MultiLabelBinarizerTransformer()
    rest_type_pipeline= Pipeline(steps= [ ('rest_type', mlb) ])

    # Cuisines Pipeline
    cuisines_pipeline= Pipeline(steps= [ ('cuisines', mlb) ])

    # Assign each column to corresponding Pipeline
    preprocessing = ColumnTransformer(transformers= [ ('Num', num_pipeline, ['approx_cost(for two people)']),
                                    ('OHE', ohe_pipeline, ['online_order', 'book_table']),
                                    ('BE', be_pipeline, ['location']),
                                    ('rest_type', rest_type_pipeline, ['rest_type']),
                                    ('cuisines', cuisines_pipeline, ['cuisines'])
                                    ])
    
    return preprocessing