from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import os
import uuid
from datetime import datetime

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "http://localhost:5173"}})  # Allow only your React frontend

# Create uploads directory if it doesn't exist
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# In-memory storage for complaints (replace with database in production)
complaints = []

@app.route("/verify-face", methods=["POST"])
def verify_face():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Invalid image"}), 400

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    cropped_faces = []
    for (x, y, w, h) in faces:
        face_img = img[y:y+h, x:x+w]
        _, buffer = cv2.imencode(".jpg", face_img)
        # Convert cropped face to base64 string (safe for JSON transport)
        cropped_faces.append(base64.b64encode(buffer).decode("utf-8"))

    return jsonify({
        "faces": len(faces),
        "cropped_faces": cropped_faces  # frontend can render <img src="data:image/jpeg;base64,...">
    })

@app.route("/submit-complaint", methods=["POST"])
def submit_complaint():
    try:
        # Get form data
        title = request.form.get('title')
        description = request.form.get('description')
        category = request.form.get('category')
        location = request.form.get('location')
        
        if not all([title, description, category]):
            return jsonify({"error": "Missing required fields"}), 400
        
        # Handle image upload
        image_path = None
        if 'image' in request.files:
            file = request.files['image']
            if file and file.filename:
                # Generate unique filename
                file_extension = os.path.splitext(file.filename)[1]
                filename = f"{uuid.uuid4()}{file_extension}"
                image_path = os.path.join(UPLOAD_FOLDER, filename)
                file.save(image_path)
        
        # Create complaint object
        complaint_id = f"C-{len(complaints) + 1000}"
        complaint = {
            "id": complaint_id,
            "title": title,
            "description": description,
            "category": category,
            "location": location,
            "image_path": image_path,
            "status": "Pending",
            "created_at": datetime.now().strftime("%Y-%m-%d"),
            "updated_at": datetime.now().strftime("%Y-%m-%d")
        }
        
        complaints.append(complaint)
        
        return jsonify({
            "message": "Complaint submitted successfully",
            "complaint_id": complaint_id
        }), 201
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/complaints", methods=["GET"])
def get_complaints():
    try:
        # Return all complaints (in production, add pagination and filtering)
        return jsonify({"complaints": complaints}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(port=5000, debug=True)
