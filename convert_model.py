import json
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import struct

# This script converts a Hugging Face model to the .nenf format.
# It is a simplified example and may need to be adapted for specific model architectures.

def create_nenf_from_huggingface(model_name_or_path, output_path):
    """
    Loads a Hugging Face model and converts it into a .nenf file.
    """
    print(f"Loading model: {model_name_or_path}...")
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    config = model.config

    print(f"Model loaded. Converting to .nenf format at {output_path}...")

    tensors = {}
    metadata = {}

    # --- Extract Metadata ---
    # These keys must match what the model_adapter expects.
    metadata["dim"] = str(config.hidden_size)
    metadata["n_layers"] = str(config.num_hidden_layers)
    metadata["n_heads"] = str(config.num_attention_heads)
    # DeepSeek V2 Lite uses GQA (Grouped-Query Attention)
    metadata["n_kv_heads"] = str(config.num_key_value_heads)
    metadata["hidden_dim"] = str(config.intermediate_size)
    # Rotary dim is often a fraction of head size, get from config if available
    # This is a common calculation, but might need adjustment.
    head_dim = config.hidden_size // config.num_attention_heads
    metadata["rotary_dim"] = str(config.rope_theta) # Placeholder, often needs to be inferred or is a fixed value per head
    metadata["rope_base"] = str(config.rope_theta)
    metadata["vocab_size"] = str(config.vocab_size)

    print("Extracted Metadata:")
    for k, v in metadata.items():
        print(f"- {k}: {v}")

    # --- Extract Tensors ---
    state_dict = model.state_dict()
    for name, tensor in state_dict.items():
        # The tensor names in .nenf must match exactly what the loader expects.
        # This requires a mapping from HF names to nen-inference names.
        # Example mapping (will need to be completed):
        # "model.embed_tokens.weight" -> "token_embedding"
        # "model.layers.0.self_attn.q_proj.weight" -> "layer0.wq"
        # ... and so on for k, v, o, w1, w2, w3, rms_att, rms_ffn
        
        # For now, we will just save them with their original names for inspection.
        # A full implementation requires a name mapping utility.
        tensors[name] = tensor.cpu().to(torch.float32)

    print(f"Extracted {len(tensors)} tensors.")

    # --- Write to .nenf file (simplified structure) ---
    # The .nenf format has a specific binary layout.
    # Header | Metadata Section | Tensor Index | Tensor Data
    # This is a conceptual implementation. The actual nen-format library would handle this.
    
    try:
        with open(output_path, "wb") as f:
            # 1. Write a simple header (magic number, version)
            f.write(b"NENF")
            f.write(struct.pack("<I", 1)) # Version 1

            # 2. Write metadata
            metadata_bytes = json.dumps(metadata).encode('utf-8')
            f.write(struct.pack("<I", len(metadata_bytes)))
            f.write(metadata_bytes)

            # 3. Write tensor index
            tensor_index = {}
            current_offset = 0 # Placeholder for where data will start
            
            # First, calculate offsets
            tensor_data_start_pos = 0 # We'll come back and write this
            
            temp_tensor_data = bytearray()
            
            for name, tensor in tensors.items():
                tensor_bytes = tensor.numpy().tobytes()
                tensor_index[name] = {
                    "offset": len(temp_tensor_data),
                    "size": len(tensor_bytes),
                    "shape": list(tensor.shape),
                    "dtype": "f32" # Assuming f32 for now
                }
                temp_tensor_data.extend(tensor_bytes)

            index_bytes = json.dumps(tensor_index).encode('utf-8')
            f.write(struct.pack("<I", len(index_bytes)))
            f.write(index_bytes)

            # 4. Write tensor data
            f.write(temp_tensor_data)

        print(f"Successfully wrote conceptual .nenf file to {output_path}")

    except Exception as e:
        print(f"Error writing .nenf file: {e}")


if __name__ == "__main__":
    # The model should be downloaded in this directory
    model_directory = "./DeepSeek-Coder-V2-Lite-Instruct"
    output_file = "deepseek_coder_v2_lite.nenf"

    if not os.path.exists(model_directory):
        print(f"Error: Model directory not found at '{model_directory}'")
        print("Please ensure the model is downloaded and the path is correct.")
    else:
        create_nenf_from_huggingface(model_directory, output_file)
