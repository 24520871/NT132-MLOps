"""Train the fraud models and register the best (by PR-AUC) as `candidate`.

Run from anywhere:  python -m usecases.fraud.train
Then: python -m mlops.registry.promote fraud --stage gate1 / gate2 / promote
"""
from mlops.training.runner import train_usecase


def main() -> None:
    train_usecase("fraud")


if __name__ == "__main__":
    main()
