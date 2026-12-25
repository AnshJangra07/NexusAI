
from pathlib import Path

import mlflow


ROOT_DIR = Path(__file__).resolve().parents[2]

TRACKING_DIR = ROOT_DIR / "mlflow_data"

DATABASE_PATH = TRACKING_DIR / "tracking.db"

ARTIFACTS_DIR = TRACKING_DIR / "artifacts"

TRACKING_URI = (
   f"sqlite:///{DATABASE_PATH.as_posix()}"
)

EXPERIMENTS = {
   "retrieval": "NexusAI-Retrieval",
   "semantic": "NexusAI-Semantic-Retrieval",
   "generation": "NexusAI-Generation",
}


def configure_tracking():

   TRACKING_DIR.mkdir(
      parents=True,
      exist_ok=True,
   )

   ARTIFACTS_DIR.mkdir(
      parents=True,
      exist_ok=True,
   )

   mlflow.set_tracking_uri(TRACKING_URI)


def get_experiment(evaluation_type: str):

   configure_tracking()

   name = EXPERIMENTS[evaluation_type]

   experiment = mlflow.get_experiment_by_name(
      name
   )

   if experiment is None:

      experiment_id = mlflow.create_experiment(
         name=name,
         artifact_location=(
               ARTIFACTS_DIR / evaluation_type
         ).as_uri(),
      )

      return experiment_id

   return experiment.experiment_id
