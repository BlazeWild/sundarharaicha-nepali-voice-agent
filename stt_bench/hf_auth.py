import os


def load_hf_token(env_path: str = ".env") -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    if not os.path.exists(env_path):
        return None
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                if "HF" in k.upper() or "TOKEN" in k.upper():
                    return v.strip().strip('"').strip("'")
            elif line.startswith("hf_"):
                return line.strip().strip('"').strip("'")
    return None
