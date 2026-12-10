"""
Convenience runner for the full offline ML pipeline:
1. Generate 1,000 synthetic student records (seed=42)
2. Preprocess and split (80% train / 20% test)
3. Train, compare, plot, and save the best model
"""

from src.data_generator import generate_synthetic_dataset
from src.train_models import train_and_evaluate


def main() -> None:
    """Execute the end-to-end data generation and model training workflow."""
    generate_synthetic_dataset()
    train_and_evaluate()


if __name__ == "__main__":
    main()
