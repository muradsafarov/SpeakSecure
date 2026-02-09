## SpeakSecure - Prototype

This repository contains the prototype implementation of **SpeakSecure**,
a voice-based authentication system developed as a Final Year Project.

---

## How to run locally

1. Create and activate a virtual environment.
2. Install dependencies:
   pip install -r requirements.txt
3. Run the backend:
   uvicorn main:app
4. Open the API documentation in a browser:
   http://127.0.0.1:8000/docs

---

## Runtime data directory

The application stores voice samples and user data at runtime in:

data/voices/

This directory is **created automatically** when a user is registered.
If, for any reason, the directory is not created automatically,
it can be manually created in the project root as:

data/voices/

---

## External dependencies

This project uses audio processing via **librosa**.
FFmpeg is required and must be available in the system PATH.

If it is not installed:
https://ffmpeg.org/download.html
