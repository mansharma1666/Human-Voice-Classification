import streamlit as st
import numpy as np
import librosa
import joblib
import tempfile
import os

st.set_page_config(page_title="Human Voice Gender Classification", layout="centered")

st.title("🎙️ Human Voice Gender Classification")
st.write("Upload an audio file (.wav / .mp3) to predict gender. If pre-trained model or scaler not present, upload them below.")

# ---------- Helpers ----------
def save_uploaded_file_to_temp(uploaded_file):
    # save uploaded_file (Streamlit UploadedFile) to a temp file and return path
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name
    return temp_path

@st.cache_resource
def load_model_from_path(path):
    return joblib.load(path)

@st.cache_resource
def load_scaler_from_path(path):
    return joblib.load(path)

# ---------- Model & Scaler: try to load from disk, else let user upload ----------
MODEL_PATH = "svm_model.pkl"
SCALER_PATH = "scaler.pkl"

model = None
scaler = None

# Try loading from local files first
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    try:
        model = load_model_from_path(MODEL_PATH)
        scaler = load_scaler_from_path(SCALER_PATH)
        st.success("✅ Loaded model and scaler from local files.")
    except Exception as e:
        st.error(f"Failed to load local model/scaler: {e}")

# If not loaded, allow user to upload them
if model is None or scaler is None:
    st.info("If you don't have local files 'svm_model.pkl' and 'scaler.pkl', upload them here.")
    col1, col2 = st.columns(2)
    with col1:
        uploaded_model = st.file_uploader("Upload svm_model.pkl", type=["pkl"])
    with col2:
        uploaded_scaler = st.file_uploader("Upload scaler.pkl", type=["pkl"])

    if uploaded_model is not None:
        model_tmp = save_uploaded_file_to_temp(uploaded_model)
        try:
            model = load_model_from_path(model_tmp)
            st.success("✅ Model uploaded and loaded.")
        except Exception as e:
            st.error(f"Could not load uploaded model: {e}")

    if uploaded_scaler is not None:
        scaler_tmp = save_uploaded_file_to_temp(uploaded_scaler)
        try:
            scaler = load_scaler_from_path(scaler_tmp)
            st.success("✅ Scaler uploaded and loaded.")
        except Exception as e:
            st.error(f"Could not load uploaded scaler: {e}")

# ---------- Audio uploader ----------
st.markdown("---")
audio_file = st.file_uploader("Upload audio file (wav / mp3)", type=["wav", "mp3"])

if audio_file is not None:
    # Save uploaded audio to temp file and load with librosa
    temp_audio_path = save_uploaded_file_to_temp(audio_file)

    try:
        y, sr = librosa.load(temp_audio_path, sr=None, mono=True)
    except Exception as e:
        st.error(f"Could not read audio file with librosa: {e}")
        st.stop()

    # Play audio in app
    st.audio(open(temp_audio_path, "rb").read(), format="audio/wav")

    # Feature extraction (match how you trained the model)
    try:
        feats = []
        # zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)
        feats.append(np.mean(zcr))

        # RMS energy
        rms = librosa.feature.rms(y=y)
        feats.append(np.mean(rms))

        # Spectral centroid & bandwidth
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        feats.append(np.mean(cent))
        spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        feats.append(np.mean(spec_bw))

        # Spectral contrast (returns (n_bands, t))
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        feats.append(np.mean(contrast))

        # MFCCs (n_mfcc=13)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        for mfcc in mfccs:
            feats.append(np.mean(mfcc))
            feats.append(np.std(mfcc))

        features = np.array(feats).reshape(1, -1)
    except Exception as e:
        st.error(f"Feature extraction failed: {e}")
        st.stop()

    # Ensure model & scaler are loaded before predicting
    if model is None or scaler is None:
        st.warning("Model and/or scaler not loaded. Please upload them above or place 'svm_model.pkl' and 'scaler.pkl' in the app folder.")
        st.stop()

    try:
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        gender = "Male" if int(prediction) == 1 else "Female"
        st.subheader(f"🔮 Predicted Gender: **{gender}**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

    # cleanup temp file
    try:
        os.remove(temp_audio_path)
    except Exception:
        pass

st.markdown("---")
st.caption("Tips: If you get ModuleNotFoundError for 'librosa' or 'soundfile', run `pip install librosa soundfile` in the same environment where you're running Streamlit.")
