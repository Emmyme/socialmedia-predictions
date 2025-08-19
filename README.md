# Social Media Engagement Predictor

A simple machine learning model that predicts whether a social media post will have high or low engagement.

## Features

- XGBoost model with 80% accuracy
- Web interface using Gradio
- Supports Instagram, Facebook, Twitter
- Predicts based on day of week, month, platform, and post type

## Usage

Select your post details:

- Day of week (0=Monday, 6=Sunday)
- Month (1-12)
- Platform (Instagram, Facebook, Twitter)
- Post type (text, image, video, carousel, poll)

Get a prediction: "High Engagement!" or "Low Engagement"

## Dataset

This model was trained on 100 social media posts from [Kaggle](https://www.kaggle.com/datasets/divyaraj2006/social-media-engagement) by Divya Raj.  

**Note:** This is a small dataset, so predictions may not be highly accurate for real-world use.

## Dependencies & Licenses

- **XGBoost** (Apache 2.0) – [https://xgboost.readthedocs.io](https://xgboost.readthedocs.io)  
- **Social Media Engagement Dataset** (Apache 2.0) – [https://www.kaggle.com/datasets/divyaraj2006/social-media-engagement](https://www.kaggle.com/datasets/divyaraj2006/social-media-engagement)  

