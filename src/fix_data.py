from datasets import load_dataset

dataset = load_dataset("emozilla/quality")
dataset.save_to_disk(r"C:\CODING\BIGBIRD\data\quality")
