
import os
from huggingface_hub import hf_hub_download
import json

def download_model_shards(repo_id, local_dir):
    if not os.path.exists(local_dir):
        print(f"Creating directory: {local_dir}")
        os.makedirs(local_dir)

    # Download the index file
    index_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json", local_dir=local_dir)
    
    with open(index_path, 'r') as f:
        index = json.load(f)

    # Get the set of unique filenames from the weight_map
    files_to_download = set(index['weight_map'].values())

    for filename in files_to_download:
        print(f"Downloading {filename}...")
        try:
            hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir, local_dir_use_symlinks=False)
            print(f"Successfully downloaded {filename}")
        except Exception as e:
            print(f"Failed to download {filename}: {e}")

if __name__ == "__main__":
    repo_id = "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"
    output_directory = "./DeepSeek-Coder-V2-Lite-Instruct"
    download_model_shards(repo_id, output_directory)
