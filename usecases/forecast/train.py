"""Train the demand-forecast models and register the best (by RMSE) as `candidate`.

Run from anywhere:  python -m usecases.forecast.train
Then: python -m mlops.registry.promote forecast --stage gate1 / gate2 / promote
"""
from mlops.training.runner import train_usecase


def main() -> None:
    train_usecase("forecast")


if __name__ == "__main__":
    main()
