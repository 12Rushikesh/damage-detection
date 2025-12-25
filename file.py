import os

PROJECT_ROOT = "damage_ai_system"

structure = {
    "app": [
        "streamlit_app.py"
    ],
    "models": {
        "production": [
            "best_v1.pt"
        ],
        "archived": [
            "best_v0.pt",
            "best_v1.pt"
        ]
    },
    "data": {
        "raw_images": [],
        "feedback_images": [],
        "labels": {
            "original": [],
            "corrected": []
        }
    },
    "memory": [
        "feedback_buffer.json"
    ],
    "agent": [
        "brain.py",
        "retrain_policy.py"
    ],
    "training": [
        "fine_tune.py",
        "data.yaml"
    ],
    "utils": [
        "iou.py",
        "versioning.py"
    ],
    "": [
        "config.yaml",
        "README.md"
    ]
}


def create_structure(base_path, tree):
    for name, content in tree.items():
        path = os.path.join(base_path, name)
        os.makedirs(path, exist_ok=True)

        if isinstance(content, list):
            for file in content:
                file_path = os.path.join(path, file)
                if not os.path.exists(file_path):
                    with open(file_path, "w") as f:
                        f.write("")
        elif isinstance(content, dict):
            create_structure(path, content)


if __name__ == "__main__":
    os.makedirs(PROJECT_ROOT, exist_ok=True)
    create_structure(PROJECT_ROOT, structure)
    print(f"✅ Project structure '{PROJECT_ROOT}' created successfully.")
