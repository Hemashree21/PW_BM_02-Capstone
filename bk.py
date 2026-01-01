#!/usr/bin/env python3
"""
Backend server with improved blink detection
Integrates with updated main.py (Version 3 - Fixed Blink Detection)
Provides WebSocket + Video streaming to frontend
"""

import argparse
import queue
import threading
import time
import tempfile
import os
from collections import deque, Counter

import cv2
import numpy as np
from PIL import Image
import sounddevice as sd
import soundfile as sf
import torch
import torch.nn as nn
from torchvision import transforms, models
import mediapipe as mp
from transformers import pipeline

from flask import Flask, Response
from flask_cors import CORS
from flask_socketio import SocketIO, emit

# -------------------------
# Flask Setup
# -------------------------
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global variables for video streaming
current_frame = None
frame_lock = threading.Lock()
is_detection_running = False

# -------------------------
# Facial Expression Model
# -------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def build_densenet(num_classes, pretrained=False, device=torch.device("cpu")):
    try:
        weights = models.DenseNet161_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet161(weights=weights)
    except:
        model = models.densenet161(pretrained=pretrained)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model.to(device)

def load_face_model(path, device):
    ckpt = torch.load(path, map_location=device)
    class_names = ckpt.get("class_names", ['angry','disgust','fear','happy','neutral','sad','surprise'])
    model = build_densenet(len(class_names), pretrained=False, device=device)

    state = ckpt.get("model_state_dict", ckpt)
    try:
        model.load_state_dict(state)
    except:
        new_state = {k.replace("module.",""):v for k,v in state.items()}
        model.load_state_dict(new_state)

    model.eval()
    return model, class_names

face_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

def predict_face_emotion(model, class_names, face_bgr, device):
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    x = face_transform(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1)
        top_prob, top_idx = torch.max(probs, 1)

    label = class_names[top_idx.item()]
    prob = float(top_prob.item())
    return label, prob

NEGATIVE_EMOTIONS = {'angry','disgust','fear','sad'}
def face_to_stress(label):
    return "Stressed" if label.lower() in NEGATIVE_EMOTIONS else "Not Stressed"

# -------------------------
# IMPROVED Blink Detection (EAR)
# -------------------------
mp_face_mesh = mp.solutions.face_mesh

# MediaPipe landmarks for eyes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 387, 385, 263, 380, 373]

def compute_EAR(landmarks, eye_indices, frame_width, frame_height):
    """Compute Eye Aspect Ratio (EAR) for blink detection."""
    points = []
    for idx in eye_indices:
        lm = landmarks[idx]
        points.append((lm.x * frame_width, lm.y * frame_height))
    
    p1, p2, p3, p4, p5, p6 = points
    
    def distance(pt_a, pt_b):
        return np.sqrt((pt_a[0] - pt_b[0])**2 + (pt_a[1] - pt_b[1])**2)
    
    vertical_1 = distance(p2, p6)
    vertical_2 = distance(p3, p5)
    horizontal = distance(p1, p4)
    
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)
    return ear

class BlinkDetector:
    """Improved blink detector with adaptive thresholding and hysteresis."""
    def __init__(self, calibration_frames=30):
        self.calibration_frames = calibration_frames
        self.ear_history = deque(maxlen=calibration_frames)
        self.ear_threshold = 0.25
        self.is_calibrated = False
        
        self.blink_counter = 0
        self.is_blinking = False
        self.consecutive_closed_frames = 0
        self.consecutive_open_frames = 0
        
        self.ear_smoothing_window = deque(maxlen=3)
        self.blink_timestamps = deque(maxlen=100)
        self.blink_window_seconds = 60
        
        self.frames_for_blink = 2
        self.frames_for_open = 2
        
    def calibrate(self, ear_value):
        """Calibrate the EAR threshold based on initial frames."""
        self.ear_history.append(ear_value)
        
        if len(self.ear_history) >= self.calibration_frames and not self.is_calibrated:
            mean_ear = np.mean(self.ear_history)
            std_ear = np.std(self.ear_history)
            self.ear_threshold = max(0.18, mean_ear - 0.7 * std_ear)
            self.is_calibrated = True
            print(f"[Blink Detector] Calibrated! EAR threshold: {self.ear_threshold:.3f}")
    
    def get_smoothed_ear(self, ear_value):
        """Apply moving average smoothing to reduce noise."""
        self.ear_smoothing_window.append(ear_value)
        return np.mean(self.ear_smoothing_window)
    
    def detect_blink(self, ear_value):
        """Detect blinks using hysteresis and state machine."""
        smoothed_ear = self.get_smoothed_ear(ear_value)
        
        if not self.is_calibrated:
            self.calibrate(smoothed_ear)
            return False
        
        blink_detected = False
        
        if smoothed_ear < self.ear_threshold:
            self.consecutive_closed_frames += 1
            self.consecutive_open_frames = 0
            
            if self.consecutive_closed_frames >= self.frames_for_blink and not self.is_blinking:
                self.is_blinking = True
        else:
            self.consecutive_open_frames += 1
            self.consecutive_closed_frames = 0
            
            if self.consecutive_open_frames >= self.frames_for_open and self.is_blinking:
                self.is_blinking = False
                blink_detected = True
                self.blink_counter += 1
                self.blink_timestamps.append(time.time())
        
        return blink_detected
    
    def get_blinks_per_minute(self):
        """Calculate blinks per minute based on recent history."""
        current_time = time.time()
        
        while self.blink_timestamps and current_time - self.blink_timestamps[0] > self.blink_window_seconds:
            self.blink_timestamps.popleft()
        
        if len(self.blink_timestamps) == 0:
            return 0.0
        
        elapsed_time = current_time - self.blink_timestamps[0] if len(self.blink_timestamps) > 0 else self.blink_window_seconds
        blinks_per_minute = len(self.blink_timestamps) * (60.0 / max(elapsed_time, 1.0))
        
        return blinks_per_minute

# -------------------------
# Speech Emotion Worker
# -------------------------
def speech_worker(q, model_name, chunk_s, sr, device):
    print("[Speech] Loading model...")
    device_id = 0 if (torch.cuda.is_available() and device!="cpu") else -1
    try:
        pipe = pipeline("audio-classification", model=model_name, device=device_id, top_k=1)
        print("[Speech] Model ready.")
    except Exception as e:
        print(f"[Speech] Failed to load model: {e}")
        return

    while True:
        try:
            rec = sd.rec(int(chunk_s*sr), samplerate=sr, channels=1, dtype='float32')
            sd.wait()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, rec, sr)
                wav = tmp.name

            try:
                out = pipe(wav)
                if out:
                    label = out[0]["label"]
                    score = float(out[0]["score"])
                else:
                    label,score = "unknown",0
                q.put((time.time(), label, score))
                print(f"[Speech Detected] Emotion: {label}  Score: {score:.2f}")
            except Exception as e:
                print("[Speech ERROR]", e)
            finally:
                if os.path.exists(wav):
                    os.remove(wav)

        except Exception as e:
            print("[Speech Worker Error]", e)
            time.sleep(1)

def speech_to_stress(label):
    lab = label.lower()
    if any(x in lab for x in ["angry","sad","fear","disgust","frustr"]):
        return "Stressed"
    if any(x in lab for x in ["happy","joy","surprise","calm"]):
        return "Not Stressed"
    if "neutral" in lab:
        return "Not Stressed"
    return "Not Stressed"

# -------------------------
# Visual-only Stress Logic
# -------------------------
def combine_visual(face_vote, blink_vote, bpm):
    if face_vote == blink_vote:
        return face_vote
    if bpm < 10 or bpm > 30:
        return "Stressed"
    return face_vote

# -------------------------
# Main Detection Loop
# -------------------------
def detection_loop(args):
    global current_frame, is_detection_running
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
        face_model, class_names = load_face_model(args.face_model, device)

        print("=== Multimodal Stress Detector Backend ===")
        print("Loaded face model with classes:", class_names)

        speech_q = queue.Queue(maxsize=50)
        last_audio = 0
        
        if args.enable_speech:
            threading.Thread(
                target=speech_worker,
                args=(speech_q, args.hf_model, args.audio_chunk_s, args.audio_sr, device),
                daemon=True
            ).start()
        else:
            print("Speech disabled.")

        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print("ERROR: Cannot access camera.")
            return

        mpfm = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        blink_detector = BlinkDetector(calibration_frames=30)
        
        current_face = ("none", 0, 0)
        current_speech = ("none", 0, 0)

        print("Detection loop started!")
        is_detection_running = True

        while is_detection_running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue
            
            disp = frame.copy()
            h, w = frame.shape[:2]

            video_available = False
            blinks_per_min = 0

            res = mpfm.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                video_available = True
                lm = res.multi_face_landmarks[0].landmark

                xs = [p.x for p in lm]
                ys = [p.y for p in lm]
                x1 = int(min(xs)*w)
                x2 = int(max(xs)*w)
                y1 = int(min(ys)*h)
                y2 = int(max(ys)*h)
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                
                if y2 > y1 and x2 > x1:
                    roi = frame[y1:y2, x1:x2]

                    left_ear = compute_EAR(lm, LEFT_EYE, w, h)
                    right_ear = compute_EAR(lm, RIGHT_EYE, w, h)
                    avg_ear = (left_ear + right_ear) / 2.0

                    blink_detected = blink_detector.detect_blink(avg_ear)
                    if blink_detected:
                        print(f"[Blink] Total: {blink_detector.blink_counter}")

                    blinks_per_min = blink_detector.get_blinks_per_minute()

                    if int(time.time() * 10) % args.face_every_frames == 0:
                        try:
                            lab, prob = predict_face_emotion(face_model, class_names, roi, device)
                            current_face = (lab, prob, time.time())
                            print(f"[Face] {lab} ({prob:.2f})")
                        except Exception as e:
                            print(f"[Face Error] {e}")

                    cv2.rectangle(disp, (x1,y1), (x2,y2), (0,255,0), 2)
                    calib_status = "✓ Calibrated" if blink_detector.is_calibrated else f"Calibrating {len(blink_detector.ear_history)}/{blink_detector.calibration_frames}"
                    cv2.putText(disp, calib_status, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

            audio_available = False
            try:
                while True:
                    ts, lab, score = speech_q.get_nowait()
                    current_speech = (lab, score, ts)
                    last_audio = ts
                    audio_available = True
            except queue.Empty:
                audio_available = (time.time()-last_audio) < 8

            if video_available:
                face_vote = face_to_stress(current_face[0])
                blink_vote = "Stressed" if (blinks_per_min < 15 or blinks_per_min > 25) else "Not Stressed"
            else:
                face_vote = blink_vote = "Unknown"

            speech_vote = speech_to_stress(current_speech[0]) if audio_available else "Unknown"

            if not audio_available and not video_available:
                final = "Unknown"
            elif audio_available and not video_available:
                final = speech_vote
            elif video_available and not audio_available:
                final = combine_visual(face_vote, blink_vote, blinks_per_min)
            else:
                votes = [v for v in (face_vote, speech_vote, blink_vote) if v in ("Stressed", "Not Stressed")]
                final = Counter(votes).most_common(1)[0][0] if votes else "Unknown"

            cv2.putText(disp, f"Face: {current_face[0]} ({current_face[1]:.2f})",
                        (10,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(disp, f"Speech: {current_speech[0]} ({current_speech[1]:.2f})",
                        (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(disp, f"Blink/min: {blinks_per_min:.1f}",
                        (10,100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(disp, f"FINAL: {final}",
                        (10,150), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0,0,255) if "Stressed" in final else (0,255,0), 3)

            with frame_lock:
                current_frame = disp.copy()

            data = {
                'face': {'label': current_face[0], 'confidence': float(current_face[1])},
                'speech': {'label': current_speech[0], 'confidence': float(current_speech[1])},
                'blinkRate': float(blinks_per_min),
                'blinkTotal': blink_detector.blink_counter,
                'blinkCalibrated': blink_detector.is_calibrated,
                'final': final
            }
            
            socketio.emit('stress_update', data)
            time.sleep(0.033)

        cap.release()
        
    except Exception as e:
        print(f"[Detection Loop Error] {e}")
        import traceback
        traceback.print_exc()

# -------------------------
# Flask Routes
# -------------------------
@app.route('/')
def index():
    """Home route"""
    return '''
    <html>
        <head><title>Stress Detector Backend</title></head>
        <body>
            <h1>✅ Stress Detector Backend is Running!</h1>
            <ul>
                <li><a href="/video_feed">Video Feed</a></li>
                <li><a href="/test">Test API</a></li>
            </ul>
            <p>WebSocket: ws://localhost:''' + str(app.config.get('PORT', 5000)) + '''</p>
        </body>
    </html>
    '''

@app.route('/test')
def test():
    """Test API endpoint"""
    return {
        'status': 'ok',
        'message': 'Backend is running',
        'detection_active': is_detection_running
    }

def generate_frames():
    """Generate video frames for streaming"""
    while True:
        with frame_lock:
            if current_frame is None:
                time.sleep(0.1)
                continue
            frame = current_frame.copy()
        
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            time.sleep(0.1)
            continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.033)

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

# -------------------------
# WebSocket Events
# -------------------------
@socketio.on('connect')
def handle_connect():
    print('✅ Client connected')

@socketio.on('disconnect')
def handle_disconnect():
    print('❌ Client disconnected')

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    import sys
    
    p = argparse.ArgumentParser()
    p.add_argument("--face_model", required=True)
    p.add_argument("--hf_model", default="firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--audio_chunk_s", type=float, default=3.0)
    p.add_argument("--audio_sr", type=int, default=16000)
    p.add_argument("--enable_speech", action="store_true")
    p.add_argument("--face_every_frames", type=int, default=6)
    p.add_argument("--force_cpu", action="store_true")
    p.add_argument("--port", type=int, default=5000)
    args = p.parse_args()
    
    app.config['PORT'] = args.port
    
    print(f"\n{'='*60}")
    print(f"🚀 Multimodal Stress Detector Backend")
    print(f"{'='*60}")
    print(f"📡 Server:       http://localhost:{args.port}")
    print(f"📹 Video:        http://localhost:{args.port}/video_feed")
    print(f"🔌 WebSocket:    ws://localhost:{args.port}")
    print(f"🧪 Test:         http://localhost:{args.port}/test")
    print(f"{'='*60}\n")
    
    # Start detection in background
    detection_thread = threading.Thread(target=detection_loop, args=(args,), daemon=True)
    detection_thread.start()
    
    # Give detection time to initialize
    time.sleep(2)
    
    # Run server
    try:
        socketio.run(app, host='0.0.0.0', port=args.port, debug=False, allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down...")
        is_detection_running = False
        sys.exit(0)