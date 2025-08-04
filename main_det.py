import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO
import os
import json
from pathlib import Path
import colorsys

class DetectionEditor:
    def __init__(self, model_path='yolov8n.pt', save_dir='detection_boxes'):
        # Initialize YOLO model
        self.model = YOLO(model_path)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # State variables
        self.current_image_path = None
        self.current_boxes = {}
        self.image_files = []
        self.current_index = 0
        self.class_colors = {}
        self.selected_box_id = None
        self.current_image = None
    
    def load_folder(self, folder_path):
        """Load all images from the specified folder"""
        if not folder_path or not os.path.exists(folder_path):
            return None, "Please select a valid folder"
        
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        self.image_files = []
        for ext in extensions:
            self.image_files.extend(Path(folder_path).glob(f'*{ext}'))
        
        self.image_files = sorted(self.image_files)
        self.current_index = 0
        
        if not self.image_files:
            return None, "No images found in the folder"
        
        return self.load_current_image()
    
    def load_current_image(self):
        """Load current image and its saved boxes if available"""
        if not self.image_files:
            return None, "No images loaded"
        
        self.current_image_path = self.image_files[self.current_index]
        self.current_image = cv2.imread(str(self.current_image_path))
        self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
        
        box_file = self.save_dir / f"{self.current_image_path.stem}_boxes.json"
        
        if box_file.exists():
            with open(box_file, 'r') as f:
                saved_data = json.load(f)
            self.current_boxes = saved_data['boxes']
            self.class_colors = saved_data.get('colors', {})
        else:
            # Run YOLO detection
            results = self.model(self.current_image)
            self.current_boxes = {}
            
            if results[0].boxes is not None:
                boxes = results[0].boxes
                
                for i, box in enumerate(boxes):
                    class_id = int(box.cls)
                    class_name = self.model.names[class_id]
                    
                    if class_name not in self.class_colors:
                        hue = (len(self.class_colors) * 0.618033988749895) % 1
                        color = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
                        self.class_colors[class_name] = [int(c * 255) for c in color]
                    
                    xyxy = box.xyxy[0].cpu().numpy()
                    self.current_boxes[f"box_{i}"] = {
                        'box': xyxy.tolist(),
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': float(box.conf)
                    }
        
        vis_image = self.visualize_boxes(self.current_image.copy())
        status = f"Image {self.current_index + 1}/{len(self.image_files)}: {self.current_image_path.name}"
        
        return vis_image, status
    
    def visualize_boxes(self, image):
        """Draw boxes on image"""
        for box_id, box_data in self.current_boxes.items():
            box = box_data['box']
            class_name = box_data['class_name']
            color = self.class_colors.get(class_name, [255, 0, 0])
            
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            label = f"{class_name} ({box_data['confidence']:.2f})"
            cv2.putText(image, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return image
    
    def get_box_list(self):
        """Get list of current boxes for dropdown"""
        return [(f"{box_id}: {data['class_name']} ({data['confidence']:.2f})", box_id) 
                for box_id, data in self.current_boxes.items()]
    
    def select_box(self, selection):
        """Select a box for editing"""
        if not selection:
            return None
        
        box_id = selection.split(':')[0]
        if box_id in self.current_boxes:
            self.selected_box_id = box_id
            box = self.current_boxes[box_id]['box']
            return {'x': box[0], 'y': box[1], 'width': box[2]-box[0], 'height': box[3]-box[1]}
        
        return None
    
    def update_box(self, box_coords):
        """Update selected box with new coordinates"""
        if not self.selected_box_id or not box_coords:
            return self.visualize_boxes(self.current_image.copy()), "No box selected"
        
        x, y = box_coords['x'], box_coords['y']
        w, h = box_coords['width'], box_coords['height']
        self.current_boxes[self.selected_box_id]['box'] = [x, y, x+w, y+h]
        
        vis_image = self.visualize_boxes(self.current_image.copy())
        return vis_image, "Box updated successfully"
    
    def delete_box(self):
        """Delete selected box"""
        if not self.selected_box_id:
            return self.visualize_boxes(self.current_image.copy()), "No box selected"
        
        if self.selected_box_id in self.current_boxes:
            del self.current_boxes[self.selected_box_id]
            self.selected_box_id = None
            
            vis_image = self.visualize_boxes(self.current_image.copy())
            return vis_image, "Box deleted", gr.update(choices=[]), None
        
        return None, "Failed to delete box", gr.update(), None
    
    def save_boxes(self):
        """Save current boxes to file"""
        if not self.current_image_path:
            return "No image loaded"
        
        box_file = self.save_dir / f"{self.current_image_path.stem}_boxes.json"
        
        save_data = {
            'image_path': str(self.current_image_path),
            'boxes': self.current_boxes,
            'colors': self.class_colors
        }
        
        with open(box_file, 'w') as f:
            json.dump(save_data, f)
        
        return f"Boxes saved to {box_file}"
    
    def next_image(self):
        """Load next image"""
        if not self.image_files:
            return None, "No images loaded"
        
        self.current_index = (self.current_index + 1) % len(self.image_files)
        return self.load_current_image()

    def prev_image(self):
        """Load previous image"""
        if not self.image_files:
            return None, "No images loaded"
        
        self.current_index = (self.current_index - 1) % len(self.image_files)
        return self.load_current_image()

    def add_new_box(self, class_name, x1, y1, w, h):
        """Add a new box with specified class and coordinates"""
        box_id = f"box_{len(self.current_boxes)}"
        while box_id in self.current_boxes:
            box_id = f"box_{int(box_id.split('_')[1]) + 1}"
        
        # Generate color for new class if needed
        if class_name not in self.class_colors:
            hue = (len(self.class_colors) * 0.618033988749895) % 1
            color = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
            self.class_colors[class_name] = [int(c * 255) for c in color]
        
        # Add new box
        self.current_boxes[box_id] = {
            'box': [x1, y1, x1 + w, y1 + h],
            'class_id': len(self.class_colors) - 1,  # Temporary class ID
            'class_name': class_name,
            'confidence': 1.0  # Default confidence for manual boxes
        }
        
        return self.visualize_boxes(self.current_image.copy()), "New box added"

def create_interface():
    editor = DetectionEditor()
    
    with gr.Blocks(title="YOLO Detection Editor") as demo:
        gr.Markdown("# YOLO Object Detection Editor")
        gr.Markdown("Load images, perform detection with YOLO, edit boxes, and save results.")
        
        with gr.Row():
            with gr.Column(scale=3):
                # Replace simple image display with interactive one
                image_display = gr.Image(
                    label="Detection Image", 
                    type="numpy",
                    interactive=True,
                    #tool="select",  # Use select tool for coordinate picking
                    #sources=["upload", "canvas"]
                )
                
                with gr.Row():
                    prev_btn = gr.Button("← Previous")
                    next_btn = gr.Button("Next →")
                
                status_text = gr.Textbox(label="Status", interactive=False)
            
            with gr.Column(scale=2):
                folder_input = gr.Textbox(label="Image Folder Path", placeholder="/path/to/images")
                load_btn = gr.Button("Load Folder", variant="primary")
                
                gr.Markdown("### Edit Boxes")
                box_dropdown = gr.Dropdown(label="Select Box to Edit", choices=[], interactive=True)
                
                with gr.Row():
                    update_btn = gr.Button("Update Box")
                    delete_btn = gr.Button("Delete Box", variant="stop")
                
                save_btn = gr.Button("Save All Boxes", variant="primary")
                save_status = gr.Textbox(label="Save Status", interactive=False)
                
                # Add new box controls
                gr.Markdown("### Add New Box")
                with gr.Row():
                    new_class = gr.Textbox(label="Class Name", placeholder="Enter class name")
                    add_box_btn = gr.Button("Add New Box", variant="primary")

        with gr.Row():
            roi_width = gr.Slider(
                label="Default ROI Width",
                minimum=10,
                maximum=500,
                value=100,
                step=10,
                interactive=True
            )
            roi_height = gr.Slider(
                label="Default ROI Height",
                minimum=10,
                maximum=500,
                value=100,
                step=10,
                interactive=True
            )
        
        # Event handlers
        def on_load_folder(folder_path):
            img, status = editor.load_folder(folder_path)
            box_list = editor.get_box_list()
            choices = [item[0] for item in box_list] if box_list else []
            return img, status, gr.update(choices=choices)

        def on_box_select(selection):
            # Update the image to highlight the selected box
            if not selection:
                return editor.visualize_boxes(editor.current_image.copy())
            editor.select_box(selection)
            return editor.visualize_boxes(editor.current_image.copy())

        def on_update_box(image, evt: gr.SelectData, width_value, height_value):
            # Update box from drawn rectangle
            if not editor.selected_box_id:
                return image, "No box selected"
            
            # Get coordinates from the event
            try:
                x1, y1 = evt.index[0], evt.index[1]
            except TypeError:
                x1, y1 = evt.index, evt.target
            
            # Use slider values for box dimensions
            if hasattr(evt, 'data'):
                w, h = evt.data['width'], evt.data['height']
            else:
                w, h = width_value, height_value
            
            x2, y2 = x1 + w, y1 + h
            
            # Ensure coordinates are within image bounds
            h, w = editor.current_image.shape[:2]
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            
            editor.current_boxes[editor.selected_box_id]['box'] = [x1, y1, x2, y2]
            
            vis_image = editor.visualize_boxes(editor.current_image.copy())
            return vis_image, "Box updated successfully"
        
        def on_next():
            img, status = editor.next_image()
            box_list = editor.get_box_list()
            choices = [item[0] for item in box_list] if box_list else []
            return img, status, gr.update(choices=choices)

        def on_prev():
            img, status = editor.prev_image()
            box_list = editor.get_box_list()
            choices = [item[0] for item in box_list] if box_list else []
            return img, status, gr.update(choices=choices)
        
        # Add this function with the other event handlers in create_interface():
        def on_delete_box():
            # Call the editor's delete_box method and unpack its returns
            img, status, dropdown_update, _ = editor.delete_box()
            return img, status, dropdown_update

        # Add new event handler
        def on_add_box(class_name, evt: gr.SelectData, width_value, height_value):
            if not class_name:
                return editor.visualize_boxes(editor.current_image.copy()), "Please enter a class name"
            
            try:
                x1, y1 = evt.index[0], evt.index[1]
            except TypeError:
                x1, y1 = evt.index, evt.target
            
            img, status = editor.add_new_box(class_name, x1, y1, width_value, height_value)
            box_list = editor.get_box_list()
            choices = [item[0] for item in box_list] if box_list else []
            
            return (
                img, 
                status, 
                gr.update(choices=choices, value=choices[-1] if choices else None),
                ""  # Clear the class name input
            )

        # Connect events
        load_btn.click(
            on_load_folder, 
            inputs=[folder_input], 
            outputs=[image_display, status_text, box_dropdown]
        )
        box_dropdown.change(
            on_box_select, 
            inputs=[box_dropdown], 
            outputs=[image_display]
        )
        image_display.select(
            on_update_box,
            inputs=[image_display, roi_width, roi_height],
            outputs=[image_display, status_text]
        )
        next_btn.click(
            on_next,
            outputs=[image_display, status_text, box_dropdown]
        )
        prev_btn.click(
            on_prev,
            outputs=[image_display, status_text, box_dropdown]
        )
        save_btn.click(
            lambda: editor.save_boxes(), 
            outputs=[save_status]
        )
        delete_btn.click(
            on_delete_box, 
            outputs=[image_display, status_text, box_dropdown]
        )
        image_display.select(
            on_add_box,
            inputs=[new_class, roi_width, roi_height],
            outputs=[image_display, status_text, box_dropdown, new_class]
        )

        return demo

if __name__ == "__main__":
    demo = create_interface()
    demo.launch(share=True)