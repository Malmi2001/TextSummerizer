import os
os.environ["HF_HUB_OFFLINE"] = "1"   # never download, only use files on disk

import gradio as gr
from transformers import pipeline

text_summary = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

def summery(text: str) -> str:
    output = text_summary(text)
    return output[0]['summary_text']

gr.close_all()

# demo = gr.Interface(fn=summery, inputs="text", outputs="text")
demo =gr.Interface(fn=summery,inputs=[gr.Textbox(placeholder="Enter text to summarize...",lines=6)],
                   outputs=[gr.Textbox(label="Summary")],
                   title="Text Summarization",
                   description="Enter text to summarize using the DistilBART model.")
demo.launch()