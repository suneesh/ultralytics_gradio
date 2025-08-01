import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")  # Light model for speed

def yolo_stream(video_path):
    cap = cv2.VideoCapture(video_path)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize for faster inference
        frame = cv2.resize(frame, (640, 360))
        
        # YOLO inference
        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()
        
        # Convert BGR to RGB for Gradio
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        # Yield original and YOLO result as a tuple
        yield frame_rgb, annotated_rgb
    
    cap.release()

with gr.Blocks() as demo:
    gr.Markdown("## Real-time YOLO Video Processing")
    
    with gr.Row():
        video_input = gr.Video(label="Upload a Video")
    
    with gr.Row():
        original_view = gr.Image(label="Original Video", type="numpy", streaming=True)
        yolo_view = gr.Image(label="YOLO Processed", type="numpy", streaming=True)
    
    # Start streaming when video uploaded
    video_input.change(
        fn=yolo_stream,
        inputs=video_input,
        outputs=[original_view, yolo_view]
    )

demo.launch()
