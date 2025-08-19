
import pandas as pd

def load_and_preprocess(csv_path):

    df = pd.read_csv(csv_path)
    
    df['post_time'] = pd.to_datetime(df['post_time'])
    
    df['day_of_week'] = df['post_time'].dt.dayofweek
    df['month'] = df['post_time'].dt.month
    
    df = pd.get_dummies(df, columns=['platform', 'post_type'], drop_first=True)
    
    threshold = df['likes'].quantile(0.9)
    df['high_engagement'] = (df['likes'] >= threshold).astype(int)
    
    return df
