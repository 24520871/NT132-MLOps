"""Train the movie recommenders and register the best (by precision@k) as `candidate`.

Run from anywhere:  python -m usecases.recsys.train
Then: python -m mlops.registry.promote recsys --stage gate1 / gate2 / promote
"""
from mlops.training.runner import train_usecase


def main() -> None:
    train_usecase("recsys")


if __name__ == "__main__":
    main()
