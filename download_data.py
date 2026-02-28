import kagglehub
import shutil
import os

path = kagglehub.dataset_download("himelsarder/cinema-hall-ticket-sales-and-customer-behavior")
print(f"Downloaded to: {path}")

# find the csv file and copy it to the current directory
target_dir = os.getcwd()
for file in os.listdir(path):
    if file.endswith('.csv'):
        source_file = os.path.join(path, file)
        target_file = os.path.join(target_dir, file)
        shutil.copy2(source_file, target_file)
        print(f"Copied {file} to {target_dir}")
