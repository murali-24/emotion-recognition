import cv2
import mediapipe as mp
import threading
import time
import torch
import numpy as np
# 1. CHANGED: Import HSEmotion instead of DeepFace
from hsemotion.facial_emotions import HSEmotionRecognizer

class RealTimeFaceSystem:
    def __init__(self):
        # 1. Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        _real_torch_load = torch.load
        def _torch_load_unsafe(path, *args, **kwargs):
            kwargs['weights_only'] = False
            return _real_torch_load(path, *args, **kwargs)
    
        # 2. Initialize HSEmotion (High Speed Emotion)
        # We load the model ONCE here so it doesn't reload every frame.
        # device='cpu' is fine for this efficient model. Use 'cuda' if you have an NVIDIA GPU.
        print("Loading Emotion Model...")
        torch.load = _torch_load_unsafe
        self.fer = HSEmotionRecognizer(model_name='enet_b0_8_best_afew', device='cpu')
        print("Emotion Model Loaded.")

        # --- THE ACT1 CRASH FIX ---
        # The old model weights look for 'act1', but your version of timm uses 'act'.
        # We manually add the missing attribute to the loaded model.
        for name, module in self.fer.model.named_modules():
            if hasattr(module, 'act'):
                module.act1 = module.act

        # 3. State variables for Threading
        self.current_emotion = "Analyzing..."
        self.emotion_lock = threading.Lock()
        self.frame_to_process = None
        self.processing_emotion = False
        self.stop_threads = False

        # Start the emotion processing worker thread
        self.emotion_thread = threading.Thread(target=self.emotion_worker)
        self.emotion_thread.daemon = True
        self.emotion_thread.start()

        # Iris Landmark Indices (MediaPipe specific)
        self.LEFT_IRIS = [474, 475, 476, 477]
        self.RIGHT_IRIS = [469, 470, 471, 472]

    def emotion_worker(self):
        """
        Background thread that runs the HSEmotion inference.
        """
        print("Emotion Thread: Started. Waiting for frames...")
        
        while not self.stop_threads:
            if self.frame_to_process is not None and not self.processing_emotion:
                self.processing_emotion = True
                
                try:
                    # 1. Convert BGR (OpenCV) to RGB (HSEmotion expects RGB)
                    face_rgb = cv2.cvtColor(self.frame_to_process, cv2.COLOR_BGR2RGB)
                    
                    # 2. Predict Emotion
                    # logits=False returns the string label and scores
                    emotion, scores = self.fer.predict_emotions(face_rgb, logits=False)
                    
                    # 3. Update Shared Variable safely
                    with self.emotion_lock:
                        self.current_emotion = emotion

                except Exception as e:
                    print(f"Emotion Thread Error: {e}")
                
                self.processing_emotion = False
                self.frame_to_process = None 
            else:
                time.sleep(0.01) # Sleep briefly to avoid busy-waiting

    def detect_iris(self, face_landmarks, src_w, src_h):
        """
        Extracts and returns the center coordinates of the left and right iris.
        """
        def get_center(iris_indices):
            cx, cy = 0, 0
            for index in iris_indices:
                pt = face_landmarks.landmark[index]
                cx += pt.x * src_w
                cy += pt.y * src_h
            return int(cx / len(iris_indices)), int(cy / len(iris_indices))

        left_center = get_center(self.LEFT_IRIS)
        right_center = get_center(self.RIGHT_IRIS)
        return left_center, right_center

    def run(self):
        cap = cv2.VideoCapture(0) # Open Laptop Camera
        
        # FPS Calculation
        prev_time = 0

        print("System Started. Press 'q' to exit.")

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            # Create RGB copy for MediaPipe (Geometry)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = frame.shape

            # --- STAGE 1: GEOMETRY (Fast) ---
            results = self.face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    
                    # 1. Draw Face Bounding Box (derived from landmarks)
                    top = int(face_landmarks.landmark[10].y * h)
                    bottom = int(face_landmarks.landmark[152].y * h)
                    left = int(face_landmarks.landmark[234].x * w)
                    right = int(face_landmarks.landmark[454].x * w)
                    
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

                    # 2. Detect and Draw Iris
                    left_iris, right_iris = self.detect_iris(face_landmarks, w, h)
                    cv2.circle(frame, left_iris, 3, (0, 0, 255), -1) 
                    cv2.circle(frame, right_iris, 3, (0, 0, 255), -1)

                    # 3. Send Crop to Emotion Thread (Non-blocking)
                    if not self.processing_emotion:
                        pad = 20
                        # Ensure crop doesn't go out of bounds
                        y1, y2 = max(0, top-pad), min(h, bottom+pad)
                        x1, x2 = max(0, left-pad), min(w, right+pad)
                        
                        roi = frame[y1:y2, x1:x2]
                        if roi.size > 0:
                            self.frame_to_process = roi.copy()

                    # Display Emotion Label
                    with self.emotion_lock:
                        label = f"Emotion: {self.current_emotion}"
                    
                    cv2.putText(frame, label, (left, top - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # --- FPS Counter ---
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            cv2.putText(frame, f'FPS: {int(fps)}', (20, 70), 
                        cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)

            cv2.imshow('Low Latency Biometric Feed', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.stop_threads = True
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = RealTimeFaceSystem()
    app.run()
