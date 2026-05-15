
from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.pagesizes import A4
from datetime import datetime
import uuid
from tensorflow.keras.applications.vgg16 import preprocess_input


# Initialize Flask app
app = Flask(__name__)



IMAGE_SIZE = 224



#model1.compile()

# Load weights only
model = load_model(r"D:\Pro Editor\BrainTumorProject\backend\model1.h5")
model(np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3)))
# Class labels
class_labels = ['glioma','meningioma','notumor','pituitary']

# Define the uploads folder
UPLOAD_FOLDER = "static/uploads"

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

#app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

# Helper function to predict tumor type
def predict_tumor(image_path):
    IMAGE_SIZE = 224
    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    
    img_array = img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions, axis=1)[0]

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]}", confidence_score
    

import tensorflow as tf
import cv2
import matplotlib.cm as cm

def generate_gradcam(image_path):
    IMAGE_SIZE = 224

    img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    last_conv_layer = model.get_layer("block5_conv3")

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        
        # If predictions is list, take first element
        if isinstance(predictions, list):
            predictions = predictions[0]

        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        print("Gradients are None")
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
    heatmap = heatmap.numpy()

    heatmap = cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    original = cv2.imread(image_path)
    original = cv2.resize(original, (IMAGE_SIZE, IMAGE_SIZE))

    superimposed_img = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

    heatmap_filename = "heatmap_" + os.path.basename(image_path)
    heatmap_path = os.path.join("static/uploads", heatmap_filename)

    cv2.imwrite(heatmap_path, superimposed_img)

    return heatmap_filename
#pdf creation
def generate_medical_pdf(patient_data, prediction_result, confidence, image_path, heatmap_path):
    
    report_id = "BT-" + str(uuid.uuid4())[:8]
    date_now = datetime.now().strftime("%d/%m/%Y %I:%M %p")

    # ✅ ADD THIS BLOCK HERE
    if not os.path.exists("static/reports"):
        os.makedirs("static/reports")

    file_path = f"static/reports/{report_id}.pdf"
    doc = SimpleDocTemplate(file_path, pagesize=A4)

    elements = []
    styles = getSampleStyleSheet()

    # Title
    elements.append(Paragraph("<b>RADIOLOGY REPORT</b>", styles['Title']))
    elements.append(Spacer(1, 0.3 * inch))

    # Patient Table
    data = [
        ["Patient Name:", patient_data["name"], "Report ID:", report_id],
        ["Age:", patient_data["age"], "Gender:", patient_data["gender"]],
        ["Doctor:", patient_data["doctor"], "Report Date:", date_now],
    ]

    table = Table(data, colWidths=[1.2*inch, 2*inch, 1.2*inch, 2*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.whitesmoke),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey)
    ]))
    elements.append(table)
    elements.append(Spacer(1, 0.5 * inch))

    # MRI Image
    elements.append(Paragraph("<b>Original MRI Image</b>", styles['Heading2']))
    elements.append(Spacer(1, 0.2 * inch))
    elements.append(Image(image_path, width=4*inch, height=4*inch))
    elements.append(Spacer(1, 0.4 * inch))

    # Grad-CAM Image
    elements.append(Paragraph("<b>Tumor Highlighted (Grad-CAM)</b>", styles['Heading2']))
    elements.append(Spacer(1, 0.2 * inch))
    elements.append(Image(heatmap_path, width=4*inch, height=4*inch))
    elements.append(Spacer(1, 0.4 * inch))

    # Impression Section
    elements.append(Paragraph("<b>Impression:</b>", styles['Heading2']))
    elements.append(Spacer(1, 0.2 * inch))

    impression_text = f"""
    {prediction_result}
    Confidence Score: {confidence}
    """

    elements.append(Paragraph(impression_text, styles['Normal']))
    elements.append(Spacer(1, 0.6 * inch))

    # Signature
    elements.append(Paragraph("Dr. AI Radiology System", styles['Normal']))
    elements.append(Paragraph("M.D Radiologist (AI Assisted)", styles['Normal']))

    doc.build(elements)

    return file_path, report_id

# Route for the main page (index.html)
from flask import jsonify

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    file_location = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_location)
    filename = file.filename

    # Get patient details from form
    patient_data = {
        "name": request.form.get("name"),
        "age": request.form.get("age"),
        "gender": request.form.get("gender"),
        "doctor": request.form.get("doctor")
    }

    result, confidence = predict_tumor(file_location)
    is_tumor = "Tumor" in result

    confidence_text = f"{confidence*100:.2f}%"

    # Generate GradCAM
   # heatmap_path = generate_gradcam(file_location)   # temporarily use original image

    heatmap_filename = generate_gradcam(file_location)
    heatmap_full_path = os.path.join("static/uploads", heatmap_filename)


    # 🔥 CALL PDF FUNCTION HERE
    pdf_path, report_id = generate_medical_pdf(
    patient_data,
    result,
    confidence_text,
    file_location,
    os.path.join("static/uploads", heatmap_filename)
)
    

    return jsonify({
    "result": result,
    "confidence": confidence_text,
    "is_tumor": is_tumor,
    "image_url": f"/static/uploads/{filename}",
    "heatmap_url": f"/static/uploads/{heatmap_filename}",
    "pdf_url": "/" + pdf_path.replace("\\", "/"),
    "report_id": report_id
})

# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=False, use_reloader=False)
