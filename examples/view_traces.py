import json

with open("cla_traces_digits.json", "r") as f:
    traces = json.load(f)

# Print sample explanation
print("Jumlah total penjelasan:", len(traces))
print("Contoh penjelasan pertama:")
print(json.dumps(traces[0], indent=2))
