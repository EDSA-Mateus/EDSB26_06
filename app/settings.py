"""Settings of the app: where the files are and the business assumptions
To change an assumption, change it here; nothing else in the code needs to change
"""

from pathlib import Path

# Folders
ROOT = Path(__file__).resolve().parents[1]  # project root (the folder that contains app/ and src/)
MODELS_DIR = ROOT / "models"  # what notebook 04 saved

# Business assumptions (EXAMPLE values): replace them with the company's real values
COST = 20  # cost of contacting one customer
SUCCESS_PCT = 30  # % of the time the action convinces the customer to stay
HORIZON_MONTHS = 12  # months of revenue that count when a customer is retained

# Interface
CURRENCY = "$"
DEFAULT_BUDGET = 100  # default number of customers the team can contact
