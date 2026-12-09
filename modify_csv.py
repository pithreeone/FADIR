import csv

input_file = "../Warehouse/Diffusion-IR/datasets/daclip_train.csv"
output_file = "../Warehouse/Diffusion-IR/datasets/daclip_train_modified.csv"

count = 0  # counter for replacements

with open(input_file, "r", newline="") as f_in, open(output_file, "w", newline="") as f_out:
    reader = csv.reader(f_in, delimiter='\t')
    writer = csv.writer(f_out, delimiter='\t')
    
    for row in reader:
        if len(row) < 2:
            writer.writerow(row)
            continue
        if "/RainTrainL" in row[1]:
            row[1] = row[1].replace("/RainTrainL", "")
            count += 1
        writer.writerow(row)

print(f"Total lines modified: {count}")
