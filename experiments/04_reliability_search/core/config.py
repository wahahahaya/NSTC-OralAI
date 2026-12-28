import yaml

REQUIRED = ("data_path", "output_dir", "path_length", "max_action_num", "batch_size", "sl_epochs", "rl_epochs", "beam_size")


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing {missing}")
    return cfg
