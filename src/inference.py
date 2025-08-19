import pandas as pd
from joblib import load

model = load("models/social_media_engagement_model.joblib")

def predict_engagement(day_of_week, month, post_type, platform, model=model):
  
    input_dict = {
        'day_of_week': day_of_week,
        'month': month,
        'platform': platform,
        'post_type': post_type
    }

    X = pd.DataFrame([input_dict])
    

    X = pd.get_dummies(X, columns=['platform', 'post_type'])
    
    for col in model.get_booster().feature_names:
        if col not in X.columns:
            X[col] = 0
    
    X = X[model.get_booster().feature_names]
    
    return "High Engagement!" if model.predict(X)[0] else "Low Engagement"
