"""Train the LSTM with the trainer named in the config file.

Usage:
    python run_training.py [config_file]   # default: runoff_10ep_k528_h256.yml
"""
import importlib
import sys
from pathlib import Path

from neuralhydrology.utils.config import Config


def start_run(config_file: Path):
    cfg = Config(config_file)

    trainer_cfg = cfg.as_dict().get("trainer", {})
    module_name = trainer_cfg.get("module")
    class_name = trainer_cfg.get("class")
    if not module_name or not class_name:
        raise ValueError("Config must specify trainer.module and trainer.class")

    module = importlib.import_module(module_name)
    trainer_cls = getattr(module, class_name)

    trainer = trainer_cls(cfg=cfg)
    trainer.initialize_training()
    trainer.train_and_validate()

    return trainer.cfg.run_dir


if __name__ == "__main__":
    config_path = Path(sys.argv[1] if len(sys.argv) > 1 else "runoff_10ep_k528_h256.yml")
    run_dir = start_run(config_path)
    print(f"RUN_DIR={run_dir}")
