import gradio as gr
import pandas as pd
import joblib
import os

# Load the model
model = joblib.load("models/social_media_engagement_model.joblib")

def predict_engagement(day_of_week, month, platform, post_type):
    """
    Make a prediction on a single post.
    
    Parameters:
    - day_of_week: int (0=Monday, 6=Sunday)
    - month: int (1-12)
    - platform: str, e.g., "Instagram", "Facebook", "Twitter"
    - post_type: str, e.g., "text", "image", "video", "carousel", "poll"
    
    Returns:
    - "High Engagement!" or "Low Engagement"
    """
    
    # Create a DataFrame for the single input
    input_dict = {
        'day_of_week': day_of_week,
        'month': month,
        'platform': platform,
        'post_type': post_type
    }
    
    # Convert to DataFrame
    X = pd.DataFrame([input_dict])
    
    # One-hot encode the categorical columns using the same columns as the trained model
    X = pd.get_dummies(X, columns=['platform', 'post_type'])
    
    # Add any missing columns that were in the training data but not in this single row
    for col in model.get_booster().feature_names:
        if col not in X.columns:
            X[col] = 0
    
    # Reorder columns to match the model
    X = X[model.get_booster().feature_names]
    
    # Make prediction
    prediction = "High Engagement!" if model.predict(X)[0] else "Low Engagement"
    
    # Get prediction probability for confidence
    prob = model.predict_proba(X)[0]
    confidence = max(prob) * 100
    
    return f"{prediction} (Confidence: {confidence:.1f}%)"

# Create the Gradio interface
iface = gr.Interface(
    fn=predict_engagement,
    inputs=[
        gr.Dropdown(
            choices=[0, 1, 2, 3, 4, 5, 6], 
            label="Day of Week (0=Monday, 6=Sunday)", 
            value=0
        ),
        gr.Dropdown(
            choices=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 
            label="Month", 
            value=1
        ),
        gr.Dropdown(
            ["Instagram", "Facebook", "Twitter"], 
            label="Platform", 
            value="Instagram"
        ),
        gr.Dropdown(
            ["text","image","video","carousel","poll"], 
            label="Post Type", 
            value="text"
        )
    ],
    outputs="text",
    title="Social Media Engagement Predictor",
    description="""
    Predict if a social media post will get high or low engagement based on its features.
    
    **Model Performance**: 80% accuracy on test data
    
    **Features Used**:
    - Day of Week (0=Monday, 6=Sunday)
    - Month (1-12)
    - Platform (Instagram, Facebook, Twitter)
    - Post Type (text, image, video, carousel, poll)
    
    **How to Use**:
    1. Select the day of the week you plan to post
    2. Choose the month
    3. Select your social media platform
    4. Pick your post type
    5. Click Submit to get your prediction!
    
    The model was trained on 100 social media posts and predicts engagement based on the 90th percentile of likes.
    """,
    examples=[
        [2, 6, "Instagram", "image"],  # Wednesday, June, Instagram, image
        [5, 12, "Facebook", "video"],  # Saturday, December, Facebook, video
        [1, 3, "Twitter", "text"],     # Tuesday, March, Twitter, text
        [6, 7, "Instagram", "carousel"], # Sunday, July, Instagram, carousel
        [4, 10, "Facebook", "poll"],   # Friday, October, Facebook, poll
    ]
)

# Launch the app
if __name__ == "__main__":
    iface.launch()
