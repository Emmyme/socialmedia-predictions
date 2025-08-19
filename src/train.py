
from preprocess import load_and_preprocess
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from joblib import dump

df = load_and_preprocess("data/social_media_engagement1.csv")

feature_cols = ['day_of_week', 'month'] + \
               [col for col in df.columns if col.startswith('platform_') or col.startswith('post_type_')]

X = df[feature_cols]
y = df['high_engagement']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

dump(model, "models/social_media_engagement_model.joblib")

