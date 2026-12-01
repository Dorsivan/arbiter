import os

import mlflow

MODEL_NAME = os.environ.get("MODEL_NAME", "")
MODEL_URL = os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1")

JUDGE_MODEL_NAME = os.environ.get("JUDGE_MODEL_NAME", MODEL_NAME)
JUDGE_MODEL_URL = os.environ.get("JUDGE_MODEL_URL", MODEL_URL)
JUDGE_API_KEY = os.environ.get("JUDGE_API_KEY", os.environ.get("OPENAI_API_KEY", ""))


_SA_TOKEN = "/var/run/secrets/kubernetes.io/serviceaccount/token"


def _apply_mlflow_auth() -> None:
    """Use the pod ServiceAccount token for the RHOAI MLflow when no auth provider exists.

    MLflow 3.10.x has no `kubernetes-namespaced` request-auth provider, so MLFLOW_TRACKING_AUTH
    would be ignored and requests would be unauthenticated. An explicit MLFLOW_TRACKING_TOKEN wins.
    """
    import importlib.metadata as md

    auth = os.environ.get("MLFLOW_TRACKING_AUTH")
    try:
        if auth and any(e.name == auth for e in md.entry_points(group="mlflow.request_auth_provider")):
            return
    except Exception:
        pass
    os.environ.pop("MLFLOW_TRACKING_AUTH", None)
    if not os.environ.get("MLFLOW_TRACKING_TOKEN") and os.path.exists(_SA_TOKEN):
        with open(_SA_TOKEN) as f:
            os.environ["MLFLOW_TRACKING_TOKEN"] = f.read().strip()


def setup_mlflow(experiment_name: str | None = None) -> None:
    """Point MLflow at the tracking server, workspace and experiment.

    On OpenShift AI the workspace is the project (namespace). The env var is
    left in place: MLflow 3.x clients with workspace support read it too.
    """
    _apply_mlflow_auth()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    workspace = os.environ.get("MLFLOW_WORKSPACE")
    if workspace:
        mlflow.set_workspace(workspace)
    mlflow.set_experiment(
        experiment_name or os.environ.get("MLFLOW_EXPERIMENT_NAME", "arbiter")
    )
