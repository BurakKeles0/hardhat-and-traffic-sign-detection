import os


LABEL_DIR =  r"C:\Users\keles\PycharmProjects\PythonProject1\dataset\traffic_sign_dataset\train\labels"
TARGET_CLASS_ID = "3"

total_files = 0
modified_files = 0
empty_files = 0

for filename in os.listdir(LABEL_DIR):
    if not filename.endswith(".txt"):
        continue

    total_files += 1
    file_path = os.path.join(LABEL_DIR, filename)

    with open(file_path, "r") as f:
        lines = f.readlines()

    #boş label dosyası
    if len(lines) == 0:
        empty_files += 1
        continue

    new_lines = []
    for line in lines:
        parts = line.strip().split()

        #bozuk satır varsa atla
        if len(parts) != 5:
            continue

        #Class ID'yi değiştir
        parts[0]= TARGET_CLASS_ID
        new_lines.append(" ".join(parts))
    with open(file_path, "w") as f:
        f.writelines("\n".join(new_lines))
    modified_files += 1

print("=== TRAFFIC SIGN CLASS MERGE DONE ===")
print(f"Total label files   : {total_files}")
print(f"Modified files      : {modified_files}")
print(f"Empty label files   : {empty_files}")



