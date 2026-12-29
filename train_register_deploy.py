import os
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from google.cloud import aiplatform, storage

PROJECT_ID = os.environ["PROJECT_ID"]
REGION = os.environ["REGION"]
ENDPOINT_ID = os.environ["ENDPOINT_ID"]
BUCKET_NAME = os.environ["BUCKET_NAME"]  # e.g. white-watch-464115-t0-mlops

MODEL_DIR = "model_artifact"
MODEL_FILE = "model.joblib"
GCS_MODEL_DIR = "smoke-test-iris/model"
SERVING_CONTAINER = "us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-5:latest"

# 1. Train a lightweight model
os.makedirs(MODEL_DIR, exist_ok=True)
X, y = load_iris(return_X_y=True)
clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X, y)
local_path = os.path.join(MODEL_DIR, MODEL_FILE)
joblib.dump(clf, local_path)
print(f"Trained model saved to {local_path}")

# 2. Upload artifact to GCS
storage_client = storage.Client(project=PROJECT_ID)
bucket = storage_client.bucket(BUCKET_NAME)
blob = bucket.blob(f"{GCS_MODEL_DIR}/{MODEL_FILE}")
blob.upload_from_filename(local_path)
artifact_uri = f"gs://{BUCKET_NAME}/{GCS_MODEL_DIR}"
print(f"Uploaded model to {artifact_uri}")

# 3. Register model in Vertex AI Model Registry
aiplatform.init(project=PROJECT_ID, location=REGION)
model = aiplatform.Model.upload(
    display_name="iris-smoke-test-model",
    artifact_uri=artifact_uri,
    serving_container_image_uri=SERVING_CONTAINER,
)
print(f"Registered model: {model.resource_name}")

# 4. Deploy to your existing Vertex AI Endpoint
endpoint = aiplatform.Endpoint(
    endpoint_name=f"projects/{PROJECT_ID}/locations/{REGION}/endpoints/{ENDPOINT_ID}"
)
model.deploy(
    endpoint=endpoint,
    deployed_model_display_name="iris-smoke-test-v1",
    machine_type="n1-standard-2",
    min_replica_count=1,
    max_replica_count=1,
    traffic_split={"0": 100},
)
print(f"Deployed to endpoint: {endpoint.resource_name}")
