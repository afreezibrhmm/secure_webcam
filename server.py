from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import cv2
import numpy as np
import tensorflow as tf
from skimage.feature import local_binary_pattern
import base64
import os
from fastapi.middleware.cors import CORSMiddleware

# Read the allowed frontend URL from environment variables, fallback to localhost
ALLOWED_ORIGIN = os.getenv("FRONTEND_URL", "http://localhost:5173")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[ALLOWED_ORIGIN], 
    allow_credentials=True,
    allow_methods=["POST"],  # Restrict strictly to POST requests for security
    allow_headers=["*"],
)

# 1. Initialize API and Model
app = FastAPI(title="Liveness Detection API")

# Allow frontend applications (like React) to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to your specific frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ... [Keep your imports and FastAPI setup at the top] ...

print("Loading AI Model...")
MODEL_PATH = "liveness_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Add the Face Detector so the AI only looks at your face, not your room
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# LBP Constants
RADIUS = 1
N_POINTS = 8 * RADIUS
IMG_SIZE = 100

class ImagePayload(BaseModel):
    image_base64: str

def process_base64_image(base64_string):
    """Securely decodes the base64 string and fixes padding issues."""
    try:
        # 1. Print the first 40 characters to diagnose what React is actually sending
        print(f"RAW PAYLOAD PREVIEW: {base64_string[:40]}...")
        
        # 2. Slice strictly at the comma to strip ANY HTML header perfectly
        if "," in base64_string:
            base64_string = base64_string.split(",")[1]
            
        # 3. Clean up any weird spaces introduced during JSON HTTP transit
        base64_string = base64_string.replace(' ', '+').strip()
            
        # 4. Fix base64 padding mathematically
        base64_string += "=" * ((4 - len(base64_string) % 4) % 4)
            
        img_data = base64.b64decode(base64_string)
        nparr = np.frombuffer(img_data, np.uint8)
        
        if len(nparr) == 0:
             raise ValueError("Byte array is completely empty! React sent a blank frame.")
             
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("OpenCV failed to decode the byte array into a matrix.")
            
        return img
    except Exception as e:
        print(f"\n--- SECURITY LAYER TRIGGERED: {str(e)} ---\n")
        raise HTTPException(status_code=400, detail="Malformed image payload or suspected injection attack.")

@app.post("/api/verify-liveness")
async def verify_liveness(payload: ImagePayload):
    try:
        # 1. Decode the image
        frame = process_base64_image(payload.image_base64)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 2. Detect and Crop the Face FIRST
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
        
        if len(faces) == 0:
            # If no face is found, bounce the request back to the frontend
            raise HTTPException(status_code=400, detail="NO FACE DETECTED. PLEASE LOOK AT THE CAMERA.")
            
        # Grab the coordinates of the first face found and crop it
        (x, y, w, h) = faces[0]
        face_crop = gray[y:y+h, x:x+w]
        
        # 3. Extract LBP Texture on the cropped face
        lbp = local_binary_pattern(face_crop, N_POINTS, RADIUS, method="uniform")
        lbp_normalized = (lbp * (255.0 / (lbp.max() if lbp.max() > 0 else 1))).astype(np.uint8)
        
        # 4. Format for CNN
        resized_lbp = cv2.resize(lbp_normalized, (IMG_SIZE, IMG_SIZE))
        input_tensor = resized_lbp.reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
        
        # 5. Model Inference
        prediction = float(model.predict(input_tensor, verbose=0)[0][0])
        
        # 6. Security Logic
        if prediction >= 0.85:
            return {"status": "success", "classification": "LIVE", "confidence": round(prediction * 100, 2)}
        elif prediction <= 0.15:
            raise HTTPException(status_code=403, detail=f"SPOOF DETECTED ({round((1-prediction)*100, 2)}%)")
        else:
            raise HTTPException(status_code=401, detail="AUTHENTICATION UNSURE. TRY AGAIN.")
            
    except HTTPException as he:
        raise he
    except Exception as e:
        print(f"Backend Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during image processing.")

# ... [Keep your uvicorn.run at the bottom] ...

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)