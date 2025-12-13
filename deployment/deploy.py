from huggingface_hub import HfApi, create_repo
import os

HF_TOKEN = os.environ.get('HF_TOKEN', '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')
HF_USERNAME = 'deepakdm411'
SPACE_NAME = f"{HF_USERNAME}/wellness-tourism-predictor"

def deploy_to_huggingface():
    api = HfApi()
    
    try:
        create_repo(repo_id=SPACE_NAME, token=HF_TOKEN, repo_type="space", space_sdk="docker", exist_ok=True)
        print(f"✓ Space: {SPACE_NAME}")
    except Exception as e:
        print(f"Space exists: {e}")
    
    files = [
        ("deployment/app.py", "app.py"),
        ("deployment/requirements.txt", "requirements.txt"),
        ("deployment/.python-version", ".python-version"),
        ("deployment/packages.txt", "packages.txt"),
        ("deployment/Dockerfile", "Dockerfile"),
        ("models/best_model.pkl", "best_model.pkl"),
        ("models/scaler.pkl", "scaler.pkl"),
        ("models/label_encoders.pkl", "label_encoders.pkl"),
        ("models/feature_metadata.json", "feature_metadata.json"),
    ]
    
    for local, repo in files:
        try:
            if os.path.exists(local):
                api.upload_file(path_or_fileobj=local, path_in_repo=repo, repo_id=SPACE_NAME, repo_type="space", token=HF_TOKEN)
                print(f"✓ {repo}")
        except Exception as e:
            print(f"Error {repo}: {e}")
    
    print(f"\n✓ Deployed: https://huggingface.co/spaces/{SPACE_NAME}")

if __name__ == "__main__":
    deploy_to_huggingface()
