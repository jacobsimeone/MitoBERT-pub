# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# Install dependencies
pip install torch transformers biopython

# Save them to a file for others
pip freeze > requirements.txt

# Run training
python train.py
