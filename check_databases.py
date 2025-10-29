import ir_datasets

print("Available WikiCLIR datasets:")
print("-" * 50)

# List all available datasets
for dataset_id in ir_datasets.registry._registered.keys():
    if 'wikiclir' in dataset_id:
        print(dataset_id)
dataset = ir_datasets.load("wikiclir/en-simple")
first_query = next(dataset.queries_iter())
print(first_query)
print(dir(first_query))
