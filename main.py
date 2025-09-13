import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import soundfile as sf

# Generate synthetic audio data and labels
def generate_synthetic_data(num_samples=20):
    data = []
    labels = []
    species = ['robin', 'owl', 'frog']
    sample_rate = 22050  # Standard audio sample rate

    for i in range(num_samples):
        species_label = species[i % len(species)]
        frequency = 500 + (i * 50)  # Varying frequency for each sample
        duration = 1  # 1 second duration

        # Generate a sine wave
        t = np.linspace(0, duration, int(sample_rate * duration), False)
        amplitude = np.sin(2 * np.pi * frequency * t)

        data.append(amplitude)
        labels.append(species_label)

    return data, labels, sample_rate

# Feature extraction function (using MFCCs)
def extract_features(audio, sample_rate):
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled

# Main function
def main():
    # Generate synthetic data
    audio_data, labels, sample_rate = generate_synthetic_data()

    # Feature extraction
    features = []
    for audio in audio_data:
        features.append(extract_features(audio, sample_rate))

    # Convert to numpy arrays
    features = np.array(features)
    labels = np.array(labels)

    # Encode labels
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(features, encoded_labels, test_size=0.2, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train the model (MLPClassifier)
    model = MLPClassifier(random_state=42, max_iter=300)
    model.fit(X_train, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

if __name__ == "__main__":
    main()