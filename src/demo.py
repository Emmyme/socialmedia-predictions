import gradio as gr
from inference import predict_engagement

def demo(day_of_week, month, platform, post_type):

    return predict_engagement(day_of_week, month, post_type, platform)

gr.Interface(
    fn=demo,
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
        gr.Dropdown(["Instagram", "Facebook", "Twitter"], label="Platform", value="Instagram"),
        gr.Dropdown(["text","image","video","carousel","poll"], label="Post Type", value="text")
    ],
    outputs="text",
    title="Social Media Engagement Predictor",
    description="Predict if a social media post will get high or low engagement based on its features."
).launch()
