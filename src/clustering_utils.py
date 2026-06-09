import seaborn as sns
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture


def load_data():
    return sns.load_dataset("penguins")


def preprocess_data(df):

    df = df.dropna()

    features = [
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g"
    ]

    X = df[features]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, df


def train_and_save_model(X_scaled):

    model = GaussianMixture(
        n_components=3,
        covariance_type="full",
        random_state=42
    )

    model.fit(X_scaled)

    joblib.dump(
        model,
        "models/gmm_model.pkl"
    )


def load_model():

    return joblib.load(
        "models/gmm_model.pkl"
    )


def plot_clusters(df):

    fig, ax = plt.subplots(figsize=(8, 5))

    scatter = ax.scatter(
        df["bill_length_mm"],
        df["flipper_length_mm"],
        c=df["Cluster"]
    )

    ax.set_title("Gaussian Mixture Model Clustering")
    ax.set_xlabel("Bill Length (mm)")
    ax.set_ylabel("Flipper Length (mm)")

    plt.colorbar(scatter)

    return fig