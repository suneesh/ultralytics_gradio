import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO
import os
import json
from pathlib import Path
import colorsys
from PIL import Image, ImageDraw

class SegmentationEditor:
    def __init__(self, model_path='yolov8n-seg.pt', save_dir='segmentation_maps'):
        # Initialize YOLO model
        self.model = YOLO(model_path)
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # State variables
        self.current_image_path = None
        self.current_masks = {}
        self.image_files = []
        self.current_index = 0
        self.class_colors = {}
        self.selected_mask_id = None
        
    def load_folder(self, folder_path):
        """Load all images from the specified folder"""
        if not folder_path or not os.path.exists(folder_path):
            return None, "Please select a valid folder"
        
        # Get all image files
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        self.image_files = []
        for ext in extensions:
            self.image_files.extend(Path(folder_path).glob(f'*{ext}'))
            self.image_files.extend(Path(folder_path).glob(f'*{ext.upper()}'))
        
        self.image_files = sorted(self.image_files)
        self.current_index = 0
        
        if not self.image_files:
            return None, "No images found in the folder"
        
        # Load first image
        return self.load_current_image()
    
    def load_current_image(self):
        """Load the current image and its saved masks if available"""
        if not self.image_files:
            return None, "No images loaded"
        
        self.current_image_path = self.image_files[self.current_index]
        image = cv2.imread(str(self.current_image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Check for saved masks
        mask_file = self.save_dir / f"{self.current_image_path.stem}_masks.json"
        
        if mask_file.exists():
            # Load saved masks
            with open(mask_file, 'r') as f:
                saved_data = json.load(f)
            
            self.current_masks = {}
            for mask_id, mask_data in saved_data['masks'].items():
                self.current_masks[mask_id] = {
                    'mask': np.array(mask_data['mask'], dtype=np.uint8),
                    'class_id': mask_data['class_id'],
                    'class_name': mask_data['class_name'],
                    'confidence': mask_data['confidence']
                }
            self.class_colors = saved_data.get('colors', {})
        else:
            # Run YOLO segmentation
            results = self.model(image)
            self.current_masks = {}
            
            if results[0].masks is not None:
                masks = results[0].masks.data.cpu().numpy()
                boxes = results[0].boxes
                
                for i, (mask, box) in enumerate(zip(masks, boxes)):
                    class_id = int(box.cls)
                    class_name = self.model.names[class_id]
                    
                    # Resize mask to image size
                    mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
                    
                    # Generate unique color for each class
                    if class_name not in self.class_colors:
                        hue = (len(self.class_colors) * 0.618033988749895) % 1
                        color = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
                        self.class_colors[class_name] = [int(c * 255) for c in color]
                    
                    self.current_masks[f"mask_{i}"] = {
                        'mask': (mask_resized > 0.5).astype(np.uint8),
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': float(box.conf)
                    }
        
        # Create visualization
        vis_image = self.visualize_masks(image)
        status = f"Image {self.current_index + 1}/{len(self.image_files)}: {self.current_image_path.name}"
        
        return vis_image, status
    
    def visualize_masks(self, base_image):
        """Create visualization with color-coded overlays"""
        overlay = base_image.copy()
        
        for mask_id, mask_data in self.current_masks.items():
            mask = mask_data['mask']
            class_name = mask_data['class_name']
            color = self.class_colors.get(class_name, [255, 0, 0])
            
            # Apply colored overlay
            colored_mask = np.zeros_like(overlay)
            colored_mask[mask > 0] = color
            
            # Blend with original image
            alpha = 0.4
            overlay = cv2.addWeighted(overlay, 1-alpha, colored_mask, alpha, 0)
            
            # Add contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 2)
            
            # Add label
            if contours:
                x, y = contours[0][0][0]
                label = f"{class_name} ({mask_data['confidence']:.2f})"
                cv2.putText(overlay, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return overlay
    
    def get_mask_list(self):
        """Get list of current masks for dropdown"""
        mask_list = []
        for mask_id, mask_data in self.current_masks.items():
            label = f"{mask_id}: {mask_data['class_name']} ({mask_data['confidence']:.2f})"
            mask_list.append((label, mask_id))
        return mask_list
    
    def select_mask(self, selection):
        """Select a mask for editing"""
        if not selection:
            return None
        
        mask_id = selection.split(':')[0]
        if mask_id in self.current_masks:
            self.selected_mask_id = mask_id
            mask = self.current_masks[mask_id]['mask']
            
            # Convert to drawable format
            mask_img = Image.fromarray((mask * 255).astype(np.uint8))
            return mask_img
        
        return None
    
    def update_mask(self, edited_mask):
        """Update the selected mask with edited version"""
        if not self.selected_mask_id or edited_mask is None:
            return self.visualize_masks(cv2.imread(str(self.current_image_path))[:,:,::-1]), "No mask selected"
        
        # Convert edited mask back to binary
        if isinstance(edited_mask, dict) and 'composite' in edited_mask:
            # Handle Gradio image editor output
            mask_array = np.array(edited_mask['composite'])
            if len(mask_array.shape) == 3:
                mask_array = mask_array[:,:,0]  # Take first channel
        else:
            mask_array = np.array(edited_mask)
            if len(mask_array.shape) == 3:
                mask_array = mask_array[:,:,0]
        
        # Threshold to binary
        binary_mask = (mask_array > 127).astype(np.uint8)
        
        # Update the mask
        self.current_masks[self.selected_mask_id]['mask'] = binary_mask
        
        # Reload and visualize
        image = cv2.imread(str(self.current_image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        vis_image = self.visualize_masks(image)
        
        return vis_image, "Mask updated successfully"
    
    def delete_mask(self):
        """Delete the selected mask"""
        if not self.selected_mask_id:
            return self.visualize_masks(cv2.imread(str(self.current_image_path))[:,:,::-1]), "No mask selected"
        
        if self.selected_mask_id in self.current_masks:
            del self.current_masks[self.selected_mask_id]
            self.selected_mask_id = None
            
            # Reload visualization
            image = cv2.imread(str(self.current_image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            vis_image = self.visualize_masks(image)
            
            return vis_image, "Mask deleted", gr.update(choices=[]), None
        
        return None, "Failed to delete mask", gr.update(), None
    
    def save_masks(self):
        """Save current masks to file"""
        if not self.current_image_path:
            return "No image loaded"
        
        mask_file = self.save_dir / f"{self.current_image_path.stem}_masks.json"
        
        # Prepare data for saving
        save_data = {
            'image_path': str(self.current_image_path),
            'masks': {},
            'colors': self.class_colors
        }
        
        for mask_id, mask_data in self.current_masks.items():
            save_data['masks'][mask_id] = {
                'mask': mask_data['mask'].tolist(),
                'class_id': mask_data['class_id'],
                'class_name': mask_data['class_name'],
                'confidence': mask_data['confidence']
            }
        
        # Save to file
        with open(mask_file, 'w') as f:
            json.dump(save_data, f)
        
        return f"Masks saved to {mask_file}"
    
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

# Create the Gradio interface
def create_interface():
    editor = SegmentationEditor()
    
    with gr.Blocks(title="YOLO Segmentation Editor") as demo:
        gr.Markdown("# YOLO Multi-Object Segmentation Editor")
        gr.Markdown("Load images, perform segmentation with YOLO, edit masks, and save results.")
        
        with gr.Row():
            with gr.Column(scale=3):
                # Image display
                image_display = gr.Image(label="Segmented Image", type="numpy")
                
                # Navigation
                with gr.Row():
                    prev_btn = gr.Button("← Previous")
                    next_btn = gr.Button("Next →")
                
                # Status
                status_text = gr.Textbox(label="Status", interactive=False)
            
            with gr.Column(scale=2):
                # Folder selection
                folder_input = gr.Textbox(label="Image Folder Path", placeholder="/path/to/images")
                load_btn = gr.Button("Load Folder", variant="primary")
                
                gr.Markdown("### Edit Masks")
                
                # Mask selection
                mask_dropdown = gr.Dropdown(label="Select Mask to Edit", choices=[], interactive=True)
                
                # Mask editor
                # mask_editor = gr.Image(
                #     label="Edit Mask",
                #     type="numpy",
                #     height=300,
                #     sources=["upload", "clipboard"],  # Changed from ["canvas"] to valid sources
                #     interactive=True,
                #     tool="sketch"  # Add drawing tool capability
                # )
                mask_editor = gr.Sketchpad(label="Edit Selected Mask", height=512, width=512, brush=10)

                # Edit controls
                with gr.Row():
                    update_btn = gr.Button("Update Mask")
                    delete_btn = gr.Button("Delete Mask", variant="stop")
                
                # Save button
                save_btn = gr.Button("Save All Masks", variant="primary")
                save_status = gr.Textbox(label="Save Status", interactive=False)
        
        # Event handlers
        def on_load_folder(folder_path):
            img, status = editor.load_folder(folder_path)
            mask_list = editor.get_mask_list()
            choices = [item[0] for item in mask_list] if mask_list else []
            # Clear the mask editor when no masks are available
            mask_editor_value = None if not choices else editor.select_mask(choices[0])
            return img, status, gr.update(choices=choices), mask_editor_value

        def on_mask_select(selection):
            mask = editor.select_mask(selection)
            return mask
        
        def on_update_mask(edited_mask):
            img, status = editor.update_mask(edited_mask)
            return img, status
        
        def on_delete_mask():
            img, status, dropdown_update, mask_clear = editor.delete_mask()
            return img, status, dropdown_update, mask_clear
        
        def on_next():
            img, status = editor.next_image()
            mask_list = editor.get_mask_list()
            choices = [item[0] for item in mask_list] if mask_list else []
            # Clear the mask editor when no masks are available
            mask_editor_value = None if not choices else editor.select_mask(choices[0])
            return img, status, gr.update(choices=choices), mask_editor_value

        def on_prev():
            img, status = editor.prev_image()
            mask_list = editor.get_mask_list()
            choices = [item[0] for item in mask_list] if mask_list else []
            # Clear the mask editor when no masks are available
            mask_editor_value = None if not choices else editor.select_mask(choices[0])
            return img, status, gr.update(choices=choices), mask_editor_value
        
        # Connect events
        load_btn.click(
            on_load_folder, 
            inputs=[folder_input], 
            outputs=[image_display, status_text, mask_dropdown, mask_editor]
        )
        mask_dropdown.change(on_mask_select, inputs=[mask_dropdown], outputs=[mask_editor])
        update_btn.click(on_update_mask, inputs=[mask_editor], outputs=[image_display, status_text])
        delete_btn.click(on_delete_mask, outputs=[image_display, status_text, mask_dropdown, mask_editor])
        save_btn.click(lambda: editor.save_masks(), outputs=[save_status])
        next_btn.click(on_next, outputs=[image_display, status_text, mask_dropdown, mask_editor])
        prev_btn.click(on_prev, outputs=[image_display, status_text, mask_dropdown, mask_editor])
    
    return demo

# Launch the app
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(share=True)