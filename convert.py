from pathlib import Path

# Input TXT file
input_file = Path("Pasted markdown.md")

# Output CSV file
output_file = Path("titanic_converted.csv")

# Read the TXT file
with open(input_file, "r", encoding="utf-8-sig") as file:
    lines = file.readlines()

# Remove line labels such as [L2], [L3], etc.
cleaned_lines = []

import re

for line in lines:
    line = re.sub(r"^\s*\[L\d+\]\s*", "", line).strip()

    if line and (
        line.startswith("PassengerId,")
        or re.match(r"^\d+,", line)
    ):
        cleaned_lines.append(line)

# Save as CSV
with open(output_file, "w", encoding="utf-8", newline="") as file:
    file.write("\n".join(cleaned_lines))

print("Conversion completed!")
print("Saved as:", output_file)
print("Total rows:", len(cleaned_lines) - 1)