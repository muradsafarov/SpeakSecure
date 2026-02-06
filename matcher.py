"""
matcher.py

This module contains all speaker verification logic used by the SpeakSecure system.
It is responsible for feature extraction (MFCC), similarity computation, and
temporal alignment using Dynamic Time Warping (DTW).
"""

# --------------------------------------------------
# Imports
# --------------------------------------------------

import librosa
import numpy as np
from scipy.spatial.distance import euclidean


# --------------------------------------------------
# MFCC Feature Extraction
# --------------------------------------------------

def extract_mfcc_mean(file_path: str) -> np.ndarray:
    """
    Extracts Mel-Frequency Cepstral Coefficients (MFCCs) from an audio file
    and returns a mean MFCC vector.

    This representation focuses on speaker characteristics rather than
    spoken content by averaging MFCCs across the temporal axis.

    Parameters:
        file_path (str): Path to the input audio file.

    Returns:
        np.ndarray: Mean MFCC feature vector.
    """

    # Load audio signal with original sampling rate
    signal, sample_rate = librosa.load(file_path, sr=None)

    # Compute MFCC features
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=13
    )

    # Normalize MFCCs to reduce amplitude and recording variations
    mfcc = (mfcc - np.mean(mfcc)) / np.std(mfcc)

    # Average MFCCs over time to obtain a fixed-length vector
    return np.mean(mfcc, axis=1)


def extract_mfcc_full(file_path: str) -> np.ndarray:
    """
    Extracts the full MFCC matrix from an audio file for DTW-based comparison.

    Unlike the mean MFCC representation, this preserves temporal information
    and allows alignment of MFCC sequences with different speaking rates.

    Parameters:
        file_path (str): Path to the input audio file.

    Returns:
        np.ndarray: Full MFCC matrix (coefficients x frames).
    """

    signal, sample_rate = librosa.load(file_path, sr=None)

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=13
    )

    # Normalize MFCCs
    mfcc = (mfcc - np.mean(mfcc)) / np.std(mfcc)

    return mfcc


# --------------------------------------------------
# Similarity Computation
# --------------------------------------------------

def euclidean_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Computes a similarity score between two MFCC vectors using
    Euclidean distance.

    The distance is converted into a bounded similarity score
    in the range (0, 1], where higher values indicate greater similarity.

    Parameters:
        vec1 (np.ndarray): First MFCC feature vector.
        vec2 (np.ndarray): Second MFCC feature vector.

    Returns:
        float: Similarity score.
    """

    distance = np.linalg.norm(vec1 - vec2)

    # Convert distance to similarity
    similarity = 1 / (1 + distance)

    return similarity


# --------------------------------------------------
# Dynamic Time Warping (DTW)
# --------------------------------------------------

def dtw_distance(mfcc1: np.ndarray, mfcc2: np.ndarray) -> float:
    """
    Computes the Dynamic Time Warping (DTW) distance between two MFCC matrices.

    DTW aligns MFCC sequences in time, making the comparison robust to
    variations in speaking speed and temporal structure.

    Parameters:
        mfcc1 (np.ndarray): MFCC matrix from enrolment audio.
        mfcc2 (np.ndarray): MFCC matrix from verification audio.

    Returns:
        float: DTW distance (lower values indicate greater similarity).
    """

    # Transpose to shape (frames x coefficients)
    seq1 = mfcc1.T
    seq2 = mfcc2.T

    n, m = len(seq1), len(seq2)

    # Initialize DTW cost matrix
    dtw_matrix = np.full((n + 1, m + 1), np.inf)
    dtw_matrix[0, 0] = 0.0

    # Populate DTW matrix
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = euclidean(seq1[i - 1], seq2[j - 1])

            dtw_matrix[i, j] = cost + min(
                dtw_matrix[i - 1, j],     # insertion
                dtw_matrix[i, j - 1],     # deletion
                dtw_matrix[i - 1, j - 1]  # match
            )

    return dtw_matrix[n, m]