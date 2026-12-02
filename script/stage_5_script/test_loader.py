from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader

for name in ["cora", "citeseer", "pubmed"]:
    loader = Dataset_Loader(dName=name)
    loader.dataset_source_folder_path = f"data/stage_5_data/{name}"
    data = loader.load()

    print("--------------------------------")