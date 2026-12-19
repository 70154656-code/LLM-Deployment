import os
import argparse
import mlflow
import mlflow.pyfunc


class QwenRealEstateWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None

    def load_context(self, context):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=dtype, low_cpu_mem_usage=True
        )
        if not torch.cuda.is_available():
            from torch.ao.quantization import quantize_dynamic
            self.model = quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)
            import gc
            gc.collect()
        if torch.cuda.is_available():
            self.model = self.model.to("cuda")
        self.model.eval()

    def predict(self, context, model_input, params=None):
        import torch

        params = params or {}
        max_new_tokens = int(params.get("max_new_tokens", 256))
        temperature = float(params.get("temperature", 0.1))

        if hasattr(model_input, "tolist"):
            prompts = model_input.tolist()
        elif isinstance(model_input, list):
            prompts = model_input
        else:
            prompts = list(model_input)

        outputs = []
        for prompt in prompts:
            inputs = self.tokenizer(str(prompt), return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.no_grad():
                gen_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            prompt_len = inputs["input_ids"].shape[1]
            text = self.tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True).strip()
            outputs.append(text)
        return outputs


def run_registration(tracking_uri: str, experiment_name: str, registered_model_name: str, model_name: str):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="qwen-1.5b-realestate-run"):
        mlflow.log_param("llm_model_name", model_name)
        mlflow.log_param("embed_model", os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
        mlflow.log_param("domain_pdf", "realestate.pdf")
        mlflow.log_metric("sample_retrieval_top_k", 4)

        python_model = QwenRealEstateWrapper(model_name=model_name)
        mlflow.pyfunc.log_model(
            artifact_path="qwen_model",
            python_model=python_model,
            registered_model_name=registered_model_name,
            pip_requirements=["mlflow", "transformers", "torch", "accelerate"],
        )
        print(f"Logged and registered '{registered_model_name}' in experiment '{experiment_name}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log and register Qwen 1.5B in MLflow")
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    parser.add_argument("--experiment", default=os.getenv("MLFLOW_EXPERIMENT_NAME", "qwen-1.5b-realestate-rag"))
    parser.add_argument("--model-registry-name", default=os.getenv("MLFLOW_MODEL_NAME", "qwen-1.5b-realestate"))
    parser.add_argument("--llm-model", default=os.getenv("LLM_MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct"))
    args = parser.parse_args()

    run_registration(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
        registered_model_name=args.model_registry_name,
        model_name=args.llm_model,
    )
