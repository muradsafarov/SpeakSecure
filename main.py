from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import os
import shutil
import hashlib
import librosa
import numpy as np

from matcher import (
    extract_mfcc_mean,
    extract_mfcc_full,
    euclidean_similarity,
    dtw_distance
)

# --------------------------------------------------
# FastAPI application setup
# --------------------------------------------------

app = FastAPI(title="SpeakSecure API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = "data/voices"

# --------------------------------------------------
# Utility: Voice Activity Detection
# --------------------------------------------------

def voice_detected(signal, rms_threshold=0.02, min_active_ratio=0.05):
    """
    Robust voice activity detection for browser-recorded audio.
    """

    rms = np.sqrt(np.mean(signal ** 2))
    if rms < rms_threshold:
        return False

    amplitude_threshold = 0.1 * np.max(np.abs(signal))
    active_samples = np.sum(np.abs(signal) > amplitude_threshold)
    active_ratio = active_samples / len(signal)

    return active_ratio > min_active_ratio


# --------------------------------------------------
# Utility: Lightweight Anti-Spoofing
# --------------------------------------------------

def anti_spoofing_check(signal, sr):
    """
    Lightweight anti-spoofing:
    - minimum duration
    - minimum energy
    - minimum variance
    """

    duration = len(signal) / sr
    if duration < 2.0:
        return False
    
    rms = np.sqrt(np.mean(signal ** 2))
    if rms < 0.01:
        return False

    if np.std(signal) < 0.005:
        return False

    return True

# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
def root():
    return {"message": "SpeakSecure API is running"}


# --------------------------------------------------
# User registration & voice enrolment
# --------------------------------------------------

@app.post("/register")
async def register_user(
    username: str = Form(...),
    password: str = Form(...),
    audio: UploadFile = File(...)
):
    if not audio.content_type or not audio.content_type.startswith("audio/"):
        return {
            "result": "Invalid input",
            "message": "Please upload a valid audio file.",
            "confidence": 0.0
        }

    user_dir = os.path.join(DATA_DIR, username)
    os.makedirs(user_dir, exist_ok=True)

    enrol_path = os.path.join(user_dir, "enrol.wav")
    with open(enrol_path, "wb") as buffer:
        shutil.copyfileobj(audio.file, buffer)

    signal, sr = librosa.load(enrol_path, sr=None)

    if not voice_detected(signal):
        return {
            "result": "Invalid input",
            "message": "No voice detected. Please speak clearly.",
            "confidence": 0.0
        }

    if not anti_spoofing_check(signal, sr):
        return {
            "result": "Invalid input",
            "message": "Potential spoofing detected.",
            "confidence": 0.0
        }

    password_hash = hashlib.sha256(password.encode()).hexdigest()
    with open(os.path.join(user_dir, "credentials.txt"), "w") as f:
        f.write(password_hash)

    return {
        "message": "User registered and voice enrolled successfully"
    }


# --------------------------------------------------
# Voice verification (authentication)
# --------------------------------------------------

@app.post("/verify")
async def verify_user(
    username: str = Form(...),
    audio: UploadFile = File(...)
):
    if not audio.content_type or not audio.content_type.startswith("audio/"):
        return {
            "result": "Invalid input",
            "message": "Please upload a valid audio file.",
            "confidence": 0.0
        }

    user_dir = os.path.join(DATA_DIR, username)
    enrol_path = os.path.join(user_dir, "enrol.wav")

    if not os.path.exists(enrol_path):
        return {
            "result": "User not registered. Please register first.",
            "confidence": 0.0
        }

    verify_path = os.path.join(user_dir, "verify.wav")
    with open(verify_path, "wb") as buffer:
        shutil.copyfileobj(audio.file, buffer)

    verify_signal, sr = librosa.load(verify_path, sr=None)

    if not voice_detected(verify_signal):
        return {
            "result": "Access Denied",
            "message": "No voice detected.",
            "confidence": 0.0
        }

    if not anti_spoofing_check(verify_signal, sr):
        return {
            "result": "Access Denied",
            "message": "Potential spoofing detected.",
            "confidence": 0.0
        }

    enrol_signal, _ = librosa.load(enrol_path, sr=None)
    if abs(len(enrol_signal) - len(verify_signal)) > 0.5 * len(enrol_signal):
        return {
            "result": "Access Denied",
            "confidence": 0.0
        }

    enrol_mfcc = extract_mfcc_mean(enrol_path)
    verify_mfcc = extract_mfcc_mean(verify_path)

    similarity = euclidean_similarity(enrol_mfcc, verify_mfcc)
    print(f"[DEBUG] MFCC mean similarity: {similarity}")

    primary_threshold = 0.95

    if similarity >= primary_threshold:
        result = "Access Granted"

    elif 0.85 <= similarity < primary_threshold:
        enrol_full = extract_mfcc_full(enrol_path)
        verify_full = extract_mfcc_full(verify_path)

        dtw_dist = dtw_distance(enrol_full, verify_full)
        print(f"[DEBUG] DTW distance: {dtw_dist}")

        if dtw_dist < 260:
            result = "Access Granted"
            similarity = 0.7
        else:
            result = "Access Denied"
            similarity = 0.3
    else:
        result = "Access Denied"

    return {
        "result": result,
        "confidence": round(float(similarity), 2)
    }


# --------------------------------------------------
# Password-based authentication
# --------------------------------------------------

@app.post("/login")
async def password_login(
    username: str = Form(...),
    password: str = Form(...)
):
    user_dir = os.path.join(DATA_DIR, username)
    credentials_path = os.path.join(user_dir, "credentials.txt")

    if not os.path.exists(credentials_path):
        return {"result": "User not found"}

    with open(credentials_path, "r") as f:
        stored_hash = f.read()

    password_hash = hashlib.sha256(password.encode()).hexdigest()

    if password_hash == stored_hash:
        return {"result": "Access Granted"}
    else:
        return {"result": "Password is incorrect"}