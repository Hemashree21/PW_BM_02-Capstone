
"""
Multimodal Real-time Stress Detector (Version 4 - With 5-min Reports & Pattern Detection)
Shows real-time detection + generates comprehensive reports every 5 minutes
"""

# python backend.py --face-model "models/densenet161_fer_from_folders_best.pth" --enable-speech --hf-model "models/best_xception_ser_model.keras"

import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import argparse
import queue
import threading
import time
import tempfile
from pathlib import Path
from collections import deque, Counter
from datetime import datetime

import cv2
import numpy as np
from PIL import Image
import sounddevice as sd
import soundfile as sf

# Import TensorFlow first to avoid protobuf conflicts
import tensorflow as tf
from tensorflow.keras.models import load_model
import librosa

# Then import torch and mediapipe
import torch
import torch.nn as nn
from torchvision import transforms, models
import mediapipe as mp

# -------------------------
# NEW: Pattern Detector Class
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
        
        # Look for repeating patterns
        for pattern_len in range(min_length, min(max_length + 1, len(emotions)//2 + 1)):
            for i in range(len(emotions) - pattern_len):
                pattern = emotions[i:i+pattern_len]
                
                # Search for this pattern later in the sequence
                for j in range(i+pattern_len, len(emotions) - pattern_len + 1):
                    candidate = emotions[j:j+pattern_len]
                    
                    # Calculate similarity
                    matches = sum(1 for a, b in zip(pattern, candidate) if a == b)
                    similarity = matches / pattern_len
                    
                    if similarity >= 0.8:  # 80% match threshold
                        detected_patterns.append({
                            'pattern': pattern,
                            'similarity': similarity,
                            'first_occurrence': i,
                            'second_occurrence': j,
                            'length': pattern_len
                        })
        
        # Remove duplicates and sort by length (longer patterns first)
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
        for idx, pattern in enumerate(patterns[:3], 1):  # Show top 3 patterns
            pattern_str = ' → '.join(pattern['pattern'])
            report += f"\n  Pattern #{idx}: [{pattern_str}]"
            report += f"\n    • Length: {pattern['length']} emotions"
            report += f"\n    • Similarity: {pattern['similarity']*100:.0f}%"
            report += f"\n    • Positions: {pattern['first_occurrence']} and {pattern['second_occurrence']}"
        
        return report
    
    def reset(self):
        """Clear all stored emotions"""
        self.emotion_sequence.clear()

# -------------------------
# NEW: Five Minute Reporter
# -------------------------
class FiveMinuteReporter:
    def __init__(self, interval_seconds=300):
        self.interval = interval_seconds
        self.start_time = time.time()
        self.last_report_time = self.start_time
        
        # Data collection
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
            return None
        
        # Calculate stress statistics
        stress_count = sum(1 for d in self.stress_decisions 
                          if 'Stressed' in d['status'] and 'Not' not in d['status'])
        not_stress_count = sum(1 for d in self.stress_decisions 
                              if 'Not Stressed' in d['status'])
        unknown_count = len(self.stress_decisions) - stress_count - not_stress_count
        
        total = len(self.stress_decisions)
        stress_percentage = (stress_count / total * 100) if total > 0 else 0
        
        # Final decision
        if stress_count > not_stress_count:
            final_status = "⚠️  STRESSED"
        elif not_stress_count > stress_count:
            final_status = "✓  NOT STRESSED"
        else:
            final_status = "?  UNCERTAIN"
        
        # Emotion analysis
        face_emotion_counts = Counter(self.face_emotions)
        speech_emotion_counts = Counter(self.speech_emotions)
        
        # Average blink rate
        avg_blink_rate = np.mean(self.blink_rates) if self.blink_rates else 0
        
        # Generate report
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
        
        # Add pattern analysis
        report += "EMOTION PATTERN ANALYSIS:\n"
        report += pattern_detector.get_pattern_report()
        report += f"\n\n{'='*70}\n"
        report += "                    END OF REPORT\n"
        report += f"{'='*70}\n\n"
        
        # Reset for next interval
        self.stress_decisions.clear()
        self.face_emotions.clear()
        self.speech_emotions.clear()
        self.blink_rates.clear()
        self.last_report_time = time.time()
        
        return report

# -------------------------
# Facial Expression Model
# -------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def build_densenet(num_classes, pretrained=False, device=torch.device("cpu")):
    try:
        weights = models.DenseNet161_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet161(weights=weights)
    except:
        model = models.densenet161(pretrained=pretrained)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model.to(device)

def load_face_model(path, device):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Error loading model with torch.load: {e}")
        print("Attempting alternative loading method...")
        try:
            ckpt = torch.load(path, map_location=device, weights_only=True)
        except:
            raise RuntimeError(f"Cannot load model from {path}. File may be corrupted.")
    
    if isinstance(ckpt, dict):
        class_names = ckpt.get("class_names", ['angry','disgust','fear','happy','neutral','sad','surprise'])
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    else:
        class_names = ['angry','disgust','fear','happy','neutral','sad','surprise']
        state = ckpt
    
    model = build_densenet(len(class_names), pretrained=False, device=device)

    try:
        model.load_state_dict(state, strict=False)
    except:
        new_state = {k.replace("module.",""):v for k,v in state.items()}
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
# IMPROVED Blink Detection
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
    h  = distance(p1, p4)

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
            print(f"[Blink Detector] Calibrated EAR threshold = {self.ear_threshold:.3f}")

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

    def reset_calibration(self):
        self.ear_history.clear()
        self.is_calibrated = False
        self.blink_counter = 0
        self.blink_timestamps.clear()


# -------------------------
# Speech Emotion Worker (Xception Model)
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
    print("[Speech] Xception SER model ready.")

    emotion_labels = [
        "angry", "disgust", "fear",
        "happy", "neutral", "sad", "surprise"
    ]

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
                print(f"[Speech Detected] Emotion: {label} Score: {score:.2f}")

            except Exception as e:
                print("[Speech ERROR]", e)
            finally:
                os.remove(wav)

        except Exception as e:
            print("[Speech Worker ERROR]", e)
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
# Main Loop
# -------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    face_model, class_names = load_face_model(args.face_model, device)

    print("=== Multimodal Stress Detector v4 (Real-time + 5-min Reports) ===")
    print("Loaded face model with classes:", class_names)
    print(f"5-minute reports will be generated every {args.report_interval} seconds")

    # Initialize new components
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
    else:
        print("Speech disabled.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Cannot access camera.")

    mpfm = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    blink_detector = BlinkDetector(calibration_frames=30)

    last_face = 0
    current_face = ("none",0,0)
    current_speech = ("none",0,0)

    print("Press 'q' to quit, 'r' to recalibrate blink detector, 'p' to show current pattern")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        disp = frame.copy()
        h, w = frame.shape[:2]

        video_available = False
        blinks_per_min = 0

        res = mpfm.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_face_landmarks:
            video_available = True
            last_face = time.time()
            lm = res.multi_face_landmarks[0].landmark

            xs = [p.x for p in lm]; ys=[p.y for p in lm]
            x1=int(min(xs)*w); x2=int(max(xs)*w)
            y1=int(min(ys)*h); y2=int(max(ys)*h)
            x1=max(0,x1); y1=max(0,y1)
            x2=min(w,x2); y2=min(h,y2)
            roi = frame[y1:y2, x1:x2]

            left_ear = compute_EAR(lm, LEFT_EYE, w, h)
            right_ear = compute_EAR(lm, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2

            if blink_detector.detect_blink(avg_ear):
                print(f"[Blink Detected] Total: {blink_detector.blink_counter}")

            blinks_per_min = blink_detector.get_blinks_per_minute()

            if int(time.time() * 10) % args.face_every_frames == 0:
                try:
                    lab,prob = predict_face_emotion(face_model, class_names, roi, device)
                    current_face = (lab,prob,time.time())
                    
                    # Add to pattern detector
                    pattern_detector.add_emotion(lab, time.time())
                    
                    print(f"[Face Detected] Emotion: {lab} Prob: {prob:.2f}")
                except:
                    pass

            cv2.rectangle(disp,(x1,y1),(x2,y2),(0,255,0),2)

            calib = "Calibrated" if blink_detector.is_calibrated else f"Calibrating {len(blink_detector.ear_history)}/30"
            cv2.putText(disp, calib, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

            cv2.putText(disp, f"EAR: {avg_ear:.3f} Thr: {blink_detector.ear_threshold:.3f}",
                        (x1, y2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)

        # Speech
        audio_available = False
        try:
            while True:
                ts, lab, score = speech_q.get_nowait()
                current_speech = (lab,score,ts)
                last_audio = ts
                audio_available = True
                
                # Add to pattern detector
                pattern_detector.add_emotion(lab, ts)
                
        except queue.Empty:
            audio_available = (time.time() - last_audio) < 8

        # Votes
        if video_available:
            face_vote = face_to_stress(current_face[0])
            blink_vote = "Stressed" if (blinks_per_min<15 or blinks_per_min>25) else "Not Stressed"
        else:
            face_vote = blink_vote = "Unknown"

        if audio_available:
            speech_vote = speech_to_stress(current_speech[0])
        else:
            speech_vote = "Unknown"

        # Final Decision
        if not audio_available and not video_available:
            final = "Unknown (no AV)"
        elif audio_available and not video_available:
            final = speech_vote
        elif video_available and not audio_available:
            final = combine_visual(face_vote, blink_vote, blinks_per_min)
        else:
            votes = [v for v in (face_vote, speech_vote, blink_vote) if v in ("Stressed","Not Stressed")]
            final = Counter(votes).most_common(1)[0][0] if votes else "Unknown"

        # Add data to 5-minute reporter
        if final != "Unknown (no AV)":
            five_min_reporter.add_data(
                stress_status=final,
                face_emotion=current_face[0],
                speech_emotion=current_speech[0] if audio_available else None,
                blink_rate=blinks_per_min if video_available else None
            )

        # Check if it's time for 5-minute report
        if five_min_reporter.should_report():
            report = five_min_reporter.generate_report(pattern_detector)
            if report:
                print(report)
            
            # Reset pattern detector for next interval
            pattern_detector.reset()

        # UI
        cv2.putText(disp,f"Face: {current_face[0]} ({current_face[1]:.2f})",
                    (10,40), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

        cv2.putText(disp,f"Speech: {current_speech[0]} ({current_speech[1]:.2f})",
                    (10,70), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

        cv2.putText(disp,f"Total Blinks: {blink_detector.blink_counter}",
                    (10,100), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

        # Show time until next report
        time_to_report = int(five_min_reporter.get_time_remaining())
        cv2.putText(disp,f"Next report: {time_to_report}s",
                    (10,130), cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,200,200),2)

        cv2.putText(disp,f"FINAL: {final}",
                    (10,170), cv2.FONT_HERSHEY_SIMPLEX,1.1,
                    (0,0,255) if "Stressed" in final else (0,255,0),3)

        cv2.imshow("Multimodal Stress Detector v4 (Xception SER)", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            print("[Recalibrating blink detector...]")
            blink_detector.reset_calibration()
        elif key == ord('p'):
            print("\nCurrent Pattern Status:")
            print(pattern_detector.get_pattern_report())

    cap.release()
    cv2.destroyAllWindows()

# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--face_model", default="F:\mera_folder\stress_detection\.vscode\densenet161_fer_from_folders_best.pth")
    p.add_argument("--hf_model", default="best_xception_ser_model.keras")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--audio_chunk_s", type=float, default=3.0)
    p.add_argument("--audio_sr", type=int, default=44100)
    p.add_argument("--enable_speech", action="store_true")
    p.add_argument("--face_every_frames", type=int, default=6)
    p.add_argument("--force_cpu", action="store_true")
    p.add_argument("--report_interval", type=int, default=300,
                   help="Interval in seconds for stress reports (default: 300 = 5 minutes)")
    args = p.parse_args()
    main(args)