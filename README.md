# Social Media Engagement Predictor

A machine learning model that predicts whether a social media post will have high or low engagement based on platform, post type, and timing features.

## 🚀 Features

- **XGBoost-based prediction model** with 80% accuracy
- **Web interface** built with Gradio for easy interaction
- **Multiple platform support**: Instagram, Facebook, Twitter
- **Various post types**: text, image, video, carousel, poll
- **Temporal features**: day of week and month analysis

## 📊 Model Performance

- **Accuracy**: 80%
- **Features**: day_of_week, month, platform (one-hot encoded), post_type (one-hot encoded)
- **Target**: Binary classification (high/low engagement based on 90th percentile of likes)

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/socialmedia-predictions.git
cd socialmedia-predictions
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 🎯 Usage

### Training the Model
```bash
python src/train.py
```

### Running the Web Interface
```bash
python src/demo.py
```
Then open http://127.0.0.1:7860 in your browser.

### Making Predictions Programmatically
```python
from src.inference import predict_engagement

# Predict engagement for a post
result = predict_engagement(
    day_of_week=2,  # Wednesday
    month=6,        # June
    post_type="image",
    platform="Instagram"
)
print(result)  # "High Engagement!" or "Low Engagement"
```

## 📁 Project Structure

```
socialmedia-predictions/
├── data/
│   └── social_media_engagement1.csv    # Training dataset
├── models/
│   └── social_media_engagement_model.joblib  # Trained model
├── src/
│   ├── preprocess.py    # Data preprocessing
│   ├── train.py         # Model training
│   ├── inference.py     # Prediction logic
│   └── demo.py          # Gradio web interface
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 📈 Dataset

The model is trained on a dataset containing:
- **100 social media posts** across different platforms
- **Features**: platform, post_type, post_time, likes, comments, shares
- **Target**: High engagement (top 10% of posts by likes)

## 🤖 Model Details

- **Algorithm**: XGBoost Classifier
- **Feature Engineering**: One-hot encoding for categorical variables
- **Evaluation**: 80/20 train-test split
- **Metrics**: Accuracy, Precision, Recall, F1-score

## 🚀 Deployment

### Hugging Face Spaces
The model is deployed on Hugging Face Spaces for easy access:
[Link to be added after deployment]

### Local Deployment
```bash
# Install dependencies
pip install -r requirements.txt

# Run the web interface
python src/demo.py
```

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📞 Contact

- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

## 🙏 Acknowledgments

- Built with [XGBoost](https://xgboost.readthedocs.io/)
- Web interface powered by [Gradio](https://gradio.app/)
- Data processing with [pandas](https://pandas.pydata.org/) and [scikit-learn](https://scikit-learn.org/)
