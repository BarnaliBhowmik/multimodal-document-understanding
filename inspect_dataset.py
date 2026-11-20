from huggingface_hub import HfApi

api = HfApi()
repo_id = "nielsr/docvqa_1200_examples"

info = api.dataset_info(repo_id, files_metadata=True)

print("Dataset:", repo_id)
print("Repository:", info.id)
print("\nAvailable files:")

total_size = 0

for file in info.siblings:
    size = getattr(file, "size", None)
    print(f"{file.rfilename} | Size: {size if size is not None else 'Unknown'}")
    if size is not None:
        total_size += size

print(f"\nTotal reported size: {total_size / (1024**3):.2f} GB")
