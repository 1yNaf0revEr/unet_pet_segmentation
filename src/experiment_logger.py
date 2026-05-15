class ExperimentLogger:
    def __init__(self, logger_name="none", project="unet-pet-segmentation", run_name=None, config=None):
        self.logger_name = (logger_name or "none").lower()
        self.run = None
        self.module = None

        if self.logger_name == "none":
            return

        if self.logger_name == "swanlab":
            try:
                import swanlab
            except ImportError as exc:
                raise ImportError("SwanLab is not installed. Run: pip install swanlab") from exc
            self.module = swanlab
            self.run = swanlab.init(
                project=project,
                experiment_name=run_name,
                config=config or {},
            )
            return

        if self.logger_name == "wandb":
            try:
                import wandb
            except ImportError as exc:
                raise ImportError("Weights & Biases is not installed. Run: pip install wandb") from exc
            self.module = wandb
            self.run = wandb.init(
                project=project,
                name=run_name,
                config=config or {},
            )
            return

        raise ValueError(f"Unknown logger: {logger_name}")

    def log(self, data, step=None):
        if self.logger_name == "none":
            return
        if self.logger_name == "swanlab":
            self.module.log(data, step=step)
        elif self.logger_name == "wandb":
            self.module.log(data, step=step)

    def finish(self):
        if self.logger_name == "none":
            return
        if hasattr(self.module, "finish"):
            self.module.finish()
