import pathlib
import unittest


class TestPersistenceConfig(unittest.TestCase):
    def test_four_slash_sqlite_uri_in_compose_and_dockerfile(self):
        repo = pathlib.Path(__file__).resolve().parent.parent
        compose = (repo / "docker-compose.yml").read_text(encoding="utf-8")
        dockerfile = (repo / "docker/Dockerfile.mlflow").read_text(encoding="utf-8")
        k8s_mlflow = (repo / "k8s/mlflow.yaml").read_text(encoding="utf-8")

        self.assertIn("sqlite:////mlflow/mlruns/mlflow.db", compose)
        self.assertIn("sqlite:////mlflow/mlruns/mlflow.db", dockerfile)
        self.assertNotIn("sqlite:///mlflow/mlruns/mlflow.db", compose)
        self.assertNotIn("sqlite:///mlflow/mlruns/mlflow.db", dockerfile)
        self.assertIn("sqlite:////mlflow/mlruns/mlflow.db", k8s_mlflow)
        self.assertNotIn("sqlite:///mlflow/mlruns/mlflow.db", k8s_mlflow)


if __name__ == "__main__":
    unittest.main()
