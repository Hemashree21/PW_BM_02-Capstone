#!/usr/bin/env python3
"""
Integrated Backend Server with Pattern Detection & 5-Min Reports
Combines app_2.py features with backend.py WebSocket streaming
"""

import argparse
import queue
import threading
import time
import tempfile
import os
from collections import deque, Counter
from datetime import datetime

import cv2
import numpy as np
from PIL import Image
import sounddevice as sd
import soundfile as sf
import torch
import torch.nn as nn
from torchvision import transforms, models
import mediapipe as mp

# TensorFlow for Xception model
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.models import load_model
import librosa

from flask import Flask, Response, jsonify, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO, emit

# -------------------------
# Flask Setup
# -------------------------
app = Flask(__name__, static_folder='.')
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global variables
current_frame = None
frame_lock = threading.Lock()
is_detection_running = False
latest_report = None
report_lock = threading.Lock()

# -------------------------
# Pattern Detector Class
# -------------------------
class EmotionPatternDetector:
    def __init__(self):
        """Detects recurring emotion patterns"""
        self.emotion_sequence = []
        
    def add_emotion(self, emotion, timestamp):
        """Add new emotion to sequence"""
        self.emotion_sequence.append({
            'emotion': emotion,
            'timestamp': timestamp
        })
        
    def find_repeating_patterns(self, min_length=3, max_length=8):
        """Find all repeating subsequences in emotion sequence"""
        if len(self.emotion_sequence) < min_length * 2:
            return []
            
        emotions = [e['emotion'] for e in self.emotion_sequence]
        detected_patterns = []
        
        for pattern_len in range(min_length, min(max_length + 1, len(emotions)//2 + 1)):
            for i in range(len(emotions) - pattern_len):
                pattern = emotions[i:i+pattern_len]
                
                for j in range(i+pattern_len, len(emotions) - pattern_len + 1):
                    candidate = emotions[j:j+pattern_len]
                    
                    matches = sum(1 for a, b in zip(pattern, candidate) if a == b)
                    similarity = matches / pattern_len
                    
                    if similarity >= 0.8:
                        detected_patterns.append({
                            'pattern': pattern,
                            'similarity': similarity,
                            'first_occurrence': i,
                            'second_occurrence': j,
                            'length': pattern_len
                        })
        
        unique_patterns = []
        seen = set()
        for p in sorted(detected_patterns, key=lambda x: x['length'], reverse=True):
            pattern_key = tuple(p['pattern'])
            if pattern_key not in seen:
                seen.add(pattern_key)
                unique_patterns.append(p)
        
        return unique_patterns
    
    def get_pattern_report(self):
        """Generate detailed pattern report"""
        patterns = self.find_repeating_patterns()
        
        if not patterns:
            return "  No recurring emotion patterns detected in this interval."
        
        report = ""
        for idx, pattern in enumerate(patterns[:3], 1):
            pattern_str = ' → '.join(pattern['pattern'])
            report += f"\n  Pattern #{idx}: [{pattern_str}]"
            report += f"\n    • Length: {pattern['length']} emotions"
            report += f"\n    • Similarity: {pattern['similarity']*100:.0f}%"
            report += f"\n    • Positions: {pattern['first_occurrence']} and {pattern['second_occurrence']}"
        
        return report
    
    def get_patterns_json(self):
        """Get patterns in JSON format for frontend"""
        patterns = self.find_repeating_patterns()
        return [{
            'pattern': ' → '.join(p['pattern']),
            'length': p['length'],
            'similarity': f"{p['similarity']*100:.0f}%"
        } for p in patterns[:3]]
    
    def reset(self):
        """Clear all stored emotions"""
        self.emotion_sequence.clear()

# -------------------------
# Five Minute Reporter
# -------------------------
class FiveMinuteReporter:
    def __init__(self, interval_seconds=300):
        self.interval = interval_seconds
        self.start_time = time.time()
        self.last_report_time = self.start_time
        
        self.stress_decisions = []
        self.face_emotions = []
        self.speech_emotions = []
        self.blink_rates = []
        
    def add_data(self, stress_status, face_emotion=None, speech_emotion=None, blink_rate=None):
        """Collect data for the current interval"""
        self.stress_decisions.append({
            'status': stress_status,
            'timestamp': time.time()
        })
        
        if face_emotion and face_emotion != "none":
            self.face_emotions.append(face_emotion)
        if speech_emotion and speech_emotion != "none":
            self.speech_emotions.append(speech_emotion)
        if blink_rate is not None and blink_rate > 0:
            self.blink_rates.append(blink_rate)
    
    def should_report(self):
        """Check if interval has elapsed"""
        return (time.time() - self.last_report_time) >= self.interval
    
    def get_time_remaining(self):
        """Get seconds until next report"""
        elapsed = time.time() - self.last_report_time
        return max(0, self.interval - elapsed)
    
    def generate_report(self, pattern_detector):
        """Generate comprehensive 5-minute report"""
        if not self.stress_decisions:
            return None, None
        
        stress_count = sum(1 for d in self.stress_decisions 
                          if 'Stressed' in d['status'] and 'Not' not in d['status'])
        not_stress_count = sum(1 for d in self.stress_decisions 
                              if 'Not Stressed' in d['status'])
        unknown_count = len(self.stress_decisions) - stress_count - not_stress_count
        
        total = len(self.stress_decisions)
        stress_percentage = (stress_count / total * 100) if total > 0 else 0
        
        if stress_count > not_stress_count:
            final_status = "⚠️  STRESSED"
        elif not_stress_count > stress_count:
            final_status = "✓  NOT STRESSED"
        else:
            final_status = "?  UNCERTAIN"
        
        face_emotion_counts = Counter(self.face_emotions)
        speech_emotion_counts = Counter(self.speech_emotions)
        avg_blink_rate = np.mean(self.blink_rates) if self.blink_rates else 0
        
        # Text report
        report = f"\n{'='*70}\n"
        report += "                5-MINUTE STRESS ANALYSIS REPORT\n"
        report += f"{'='*70}\n"
        report += f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += f"{'='*70}\n\n"
        report += f"FINAL STATUS FOR INTERVAL: {final_status}\n"
        report += f"{'='*70}\n\n"
        report += "STRESS BREAKDOWN:\n"
        report += f"  • Stress Percentage: {stress_percentage:.1f}%\n"
        report += f"  • Stressed: {stress_count}/{total} samples\n"
        report += f"  • Not Stressed: {not_stress_count}/{total} samples\n"
        report += f"  • Unknown: {unknown_count}/{total} samples\n\n"
        
        if face_emotion_counts:
            report += "FACIAL EMOTIONS DETECTED:\n"
            for emotion, count in face_emotion_counts.most_common(5):
                percentage = (count / len(self.face_emotions)) * 100
                report += f"  • {emotion.capitalize()}: {count} times ({percentage:.1f}%)\n"
            report += "\n"
        
        if speech_emotion_counts:
            report += "SPEECH EMOTIONS DETECTED:\n"
            for emotion, count in speech_emotion_counts.most_common(5):
                percentage = (count / len(self.speech_emotions)) * 100
                report += f"  • {emotion.capitalize()}: {count} times ({percentage:.1f}%)\n"
            report += "\n"
        
        if self.blink_rates:
            report += "BLINK RATE ANALYSIS:\n"
            report += f"  • Average: {avg_blink_rate:.1f} blinks/minute\n"
            report += f"  • Range: {min(self.blink_rates):.1f} - {max(self.blink_rates):.1f}\n"
            if avg_blink_rate < 15:
                report += f"  • Status: Below normal (possible concentration/stress)\n"
            elif avg_blink_rate > 25:
                report += f"  • Status: Above normal (possible stress/fatigue)\n"
            else:
                report += f"  • Status: Normal range\n"
            report += "\n"
        
        report += "EMOTION PATTERN ANALYSIS:\n"
        report += pattern_detector.get_pattern_report()
        report += f"\n\n{'='*70}\n"
        report += "                    END OF REPORT\n"
        report += f"{'='*70}\n\n"
        
        # JSON report for frontend
        json_report = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'finalStatus': final_status,
            'stressPercentage': round(stress_percentage, 1),
            'stressCount': stress_count,
            'notStressCount': not_stress_count,
            'unknownCount': unknown_count,
            'totalSamples': total,
            'faceEmotions': [{'emotion': e, 'count': c, 'percentage': round((c/len(self.face_emotions))*100, 1)} 
                            for e, c in face_emotion_counts.most_common(5)],
            'speechEmotions': [{'emotion': e, 'count': c, 'percentage': round((c/len(self.speech_emotions))*100, 1)} 
                              for e, c in speech_emotion_counts.most_common(5)],
            'blinkRate': {
                'average': round(avg_blink_rate, 1),
                'min': round(min(self.blink_rates), 1) if self.blink_rates else 0,
                'max': round(max(self.blink_rates), 1) if self.blink_rates else 0,
                'status': 'Below normal' if avg_blink_rate < 15 else ('Above normal' if avg_blink_rate > 25 else 'Normal')
            },
            'patterns': pattern_detector.get_patterns_json()
        }
        
        self.stress_decisions.clear()
        self.face_emotions.clear()
        self.speech_emotions.clear()
        self.blink_rates.clear()
        self.last_report_time = time.time()
        
        return report, json_report

# -------------------------
# Facial Expression Model
# -------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def build_densenet(num_classes, pretrained=False, device=torch.device("cpu")):
    try:
        weights = models.DenseNet161_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet161(weights=weights)
    except Exception:
        model = models.densenet161(pretrained=pretrained)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model.to(device)

def load_face_model(path, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception:
        ckpt = torch.load(path, map_location=device)
    
    if isinstance(ckpt, dict):
        class_names = ckpt.get("class_names", ['angry','disgust','fear','happy','neutral','sad','surprise'])
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    else:
        class_names = ['angry','disgust','fear','happy','neutral','sad','surprise']
        state = ckpt
    
    model = build_densenet(len(class_names), pretrained=False, device=device)
    
    try:
        model.load_state_dict(state, strict=False)
    except Exception:
        new_state = {k.replace("module.",""): v for k, v in state.items()}
        model.load_state_dict(new_state, strict=False)
    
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
# Blink Detection
# -------------------------
mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 387, 385, 263, 380, 373]

def compute_EAR(landmarks, eye_indices, frame_width, frame_height):
    points = []
    for idx in eye_indices:
        lm = landmarks[idx]
        points.append((lm.x * frame_width, lm.y * frame_height))
    
    p1, p2, p3, p4, p5, p6 = points
    
    def distance(a, b):
        return np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)
    
    v1 = distance(p2, p6)
    v2 = distance(p3, p5)
    h = distance(p1, p4)
    
    return (v1 + v2) / (2.0 * h + 1e-6)

class BlinkDetector:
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
    
    def calibrate(self, ear):
        self.ear_history.append(ear)
        if len(self.ear_history) >= self.calibration_frames and not self.is_calibrated:
            mean = np.mean(self.ear_history)
            std = np.std(self.ear_history)
            self.ear_threshold = max(0.18, mean - 0.7 * std)
            self.is_calibrated = True
            print(f"[Blink] Calibrated! Threshold = {self.ear_threshold:.3f}")
    
    def get_smoothed_ear(self, ear):
        self.ear_smoothing_window.append(ear)
        return np.mean(self.ear_smoothing_window)
    
    def detect_blink(self, ear):
        ear = self.get_smoothed_ear(ear)
        if not self.is_calibrated:
            self.calibrate(ear)
            return False
        
        blink = False
        
        if ear < self.ear_threshold:
            self.consecutive_closed_frames += 1
            self.consecutive_open_frames = 0
            if self.consecutive_closed_frames >= self.frames_for_blink and not self.is_blinking:
                self.is_blinking = True
        else:
            self.consecutive_open_frames += 1
            self.consecutive_closed_frames = 0
            if self.consecutive_open_frames >= self.frames_for_open and self.is_blinking:
                self.is_blinking = False
                blink = True
                self.blink_counter += 1
                self.blink_timestamps.append(time.time())
        
        return blink
    
    def get_blinks_per_minute(self):
        now = time.time()
        while self.blink_timestamps and now - self.blink_timestamps[0] > self.blink_window_seconds:
            self.blink_timestamps.popleft()
        if not self.blink_timestamps:
            return 0.0
        elapsed = now - self.blink_timestamps[0]
        return len(self.blink_timestamps) * (60 / max(elapsed, 1))

# -------------------------
# Speech Emotion (Xception)
# -------------------------
def load_xception_ser_model(model_path):
    return load_model(model_path)

def preprocess_audio_for_xception(wav_path, sr=44100, duration=3):
    audio, _ = librosa.load(wav_path, sr=sr, duration=duration)
    
    expected = sr * duration
    if len(audio) < expected:
        audio = np.pad(audio, (0, expected - len(audio)))
    else:
        audio = audio[:expected]
    
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=299, n_fft=2048, hop_length=512)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec_db = cv2.resize(mel_spec_db, (299, 299))
    mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
    mel_spec_rgb = np.stack([mel_spec_db] * 3, axis=-1)
    mel_spec_rgb = np.expand_dims(mel_spec_rgb, axis=0)
    
    return mel_spec_rgb

def speech_worker(q, model_path, chunk_s, sr, device):
    print("[Speech] Loading Xception SER model...")
    ser_model = load_xception_ser_model(model_path)
    print("[Speech] Model ready.")
    
    emotion_labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    
    while True:
        try:
            rec = sd.rec(int(chunk_s * sr), samplerate=sr, channels=1, dtype='float32')
            sd.wait()
            
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, rec, sr)
                wav = tmp.name
            
            try:
                x = preprocess_audio_for_xception(wav, sr=sr, duration=int(chunk_s))
                preds = ser_model.predict(x, verbose=0)
                idx = np.argmax(preds)
                score = float(preds[0][idx])
                label = emotion_labels[idx]
                
                q.put((time.time(), label, score))
                print(f"[Speech] {label} ({score:.2f})")
            except Exception as e:
                print(f"[Speech Error] {e}")
            finally:
                os.remove(wav)
        except Exception as e:
            print(f"[Speech Worker Error] {e}")
            time.sleep(1)

def speech_to_stress(label):
    lab = label.lower()
    if any(x in lab for x in ["angry","sad","fear","disgust"]):
        return "Stressed"
    return "Not Stressed"

# -------------------------
# Visual Stress Logic
# -------------------------
def combine_visual(face_vote, blink_vote, bpm):
    if face_vote == blink_vote:
        return face_vote
    if bpm < 10 or bpm > 30:
        return "Stressed"
    return face_vote

# -------------------------
# Detection Loop
# -------------------------
def detection_loop(args):
    global current_frame, is_detection_running, latest_report
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
        face_model, class_names = load_face_model(args.face_model, device)
        
        print("=== Integrated Stress Detector Backend ===")
        print(f"Device: {device}")
        print(f"Classes: {class_names}")
        
        pattern_detector = EmotionPatternDetector()
        five_min_reporter = FiveMinuteReporter(interval_seconds=args.report_interval)
        
        speech_q = queue.Queue(maxsize=50)
        last_audio = 0
        
        if args.enable_speech:
            threading.Thread(
                target=speech_worker,
                args=(speech_q, args.hf_model, args.audio_chunk_s, args.audio_sr, device),
                daemon=True
            ).start()
        
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print("ERROR: Cannot access camera")
            return
        
        mpfm = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        blink_detector = BlinkDetector(calibration_frames=30)
        current_face = ("none", 0, 0)
        current_speech = ("none", 0, 0)
        
        print("Detection started!")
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
                x1 = max(0, int(min(xs)*w))
                x2 = min(w, int(max(xs)*w))
                y1 = max(0, int(min(ys)*h))
                y2 = min(h, int(max(ys)*h))
                
                if y2 > y1 and x2 > x1:
                    roi = frame[y1:y2, x1:x2]
                    
                    left_ear = compute_EAR(lm, LEFT_EYE, w, h)
                    right_ear = compute_EAR(lm, RIGHT_EYE, w, h)
                    avg_ear = (left_ear + right_ear) / 2
                    
                    if blink_detector.detect_blink(avg_ear):
                        print(f"[Blink] Total: {blink_detector.blink_counter}")
                    
                    blinks_per_min = blink_detector.get_blinks_per_minute()
                    
                    if int(time.time() * 10) % args.face_every_frames == 0:
                        try:
                            lab, prob = predict_face_emotion(face_model, class_names, roi, device)
                            current_face = (lab, prob, time.time())
                            pattern_detector.add_emotion(lab, time.time())
                            print(f"[Face] {lab} ({prob:.2f})")
                        except Exception as e:
                            print(f"[Face Error] {e}")
                    
                    cv2.rectangle(disp, (x1,y1), (x2,y2), (0,255,0), 2)
                    calib = "✓" if blink_detector.is_calibrated else f"{len(blink_detector.ear_history)}/30"
                    cv2.putText(disp, calib, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
            
            audio_available = False
            try:
                while True:
                    ts, lab, score = speech_q.get_nowait()
                    current_speech = (lab, score, ts)
                    last_audio = ts
                    audio_available = True
                    pattern_detector.add_emotion(lab, ts)
            except queue.Empty:
                audio_available = (time.time() - last_audio) < 8
            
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
            
            if final != "Unknown":
                five_min_reporter.add_data(
                    stress_status=final,
                    face_emotion=current_face[0],
                    speech_emotion=current_speech[0] if audio_available else None,
                    blink_rate=blinks_per_min if video_available else None
                )
            
            if five_min_reporter.should_report():
                text_report, json_report = five_min_reporter.generate_report(pattern_detector)
                if text_report and json_report:
                    print(text_report)
                    with report_lock:
                        latest_report = json_report
                    socketio.emit('stress_report', json_report)
                pattern_detector.reset()
            
            cv2.putText(disp, f"Face: {current_face[0]} ({current_face[1]:.2f})",
                       (10,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(disp, f"Speech: {current_speech[0]} ({current_speech[1]:.2f})",
                       (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(disp, f"Total Blinks: {blink_detector.blink_counter}",
                       (10,100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            
            time_to_report = int(five_min_reporter.get_time_remaining())
            cv2.putText(disp, f"Next report: {time_to_report}s",
                       (10,130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)
            
            cv2.putText(disp, f"FINAL: {final}",
                       (10,170), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                       (0,0,255) if "Stressed" in final else (0,255,0), 3)
            
            with frame_lock:
                current_frame = disp.copy()
            
            data = {
                'face': {'label': current_face[0], 'confidence': float(current_face[1])},
                'speech': {'label': current_speech[0], 'confidence': float(current_speech[1])},
                'blinkRate': float(blinks_per_min),
                'blinkTotal': blink_detector.blink_counter,
                'final': final,
                'timeToReport': time_to_report
            }
            socketio.emit('stress_update', data)
            
            time.sleep(0.033)
        
        cap.release()
        
    except Exception as e:
        print(f"[Detection Error] {e}")
        import traceback
        traceback.print_exc()

# -------------------------
# Flask Routes
# -------------------------
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            with frame_lock:
                if current_frame is None:
                    time.sleep(0.1)
                    continue
                _, buffer = cv2.imencode('.jpg', current_frame)
                frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.033)
    
    return Response(
        generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/latest_report')
def get_latest_report():
    with report_lock:
        if latest_report is None:
            return jsonify({
                'available': False,
                'message': 'No report generated yet.'
            }), 404
        return jsonify({
            'available': True,
            'report': latest_report
        })

@app.route('/status')
def status():
    return jsonify({
        'detectionRunning': bool(is_detection_running)
    })

@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

# -------------------------
# Socket.IO Events
# -------------------------
@socketio.on('connect')
def handle_connect():
    emit('connected', {'message': 'Connected to stress detector backend.'})

# -------------------------
# Main / Argument Parser
# -------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Integrated Stress Detector Backend (Video + Audio + 5-min Reports)"
    )
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index for OpenCV VideoCapture')
    parser.add_argument('--face-model', type=str, required=True,
                        help='Path to facial emotion DenseNet model (.pth)')
    parser.add_argument('--hf-model', type=str, default='xception_ser.h5',
                        help='Path to Xception-based SER model (.h5)')
    parser.add_argument('--enable-speech', action='store_true',
                        help='Enable speech emotion recognition')
    parser.add_argument('--audio-chunk-s', type=float, default=3.0,
                        help='Length of audio chunk in seconds for SER')
    parser.add_argument('--audio-sr', type=int, default=44100,
                        help='Audio sampling rate')
    parser.add_argument('--face-every-frames', type=int, default=5,
                        help='Modulo factor for how often to run face emotion (time.time()*10 %% N == 0)')
    parser.add_argument('--report-interval', type=int, default=300,
                        help='Interval in seconds for 5-minute reports')
    parser.add_argument('--force-cpu', action='store_true',
                        help='Force CPU even if CUDA is available')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='Flask host')
    parser.add_argument('--port', type=int, default=5000,
                        help='Flask port')
    parser.add_argument('--debug', action='store_true',
                        help='Run Flask in debug mode')
    return parser.parse_args()

def main():
    global is_detection_running
    args = parse_args()

    det_thread = threading.Thread(
        target=detection_loop,
        args=(args,),
        daemon=True
    )
    det_thread.start()

    try:
        socketio.run(app, host=args.host, port=args.port, debug=args.debug)
    finally:
        # Graceful shutdown of detection loop
        is_detection_running = False
        det_thread.join(timeout=2.0)

if __name__ == '__main__':
    main()
