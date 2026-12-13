"""One fixed update count, irrespective of individual GPU throughput."""


def budget(config):
    n = config["steps"]
    if type(n) is not int or n < 3:
        raise ValueError("Укажите общее число шагов steps >= 3 в config.json")
    if min(config["micro_batch"], config["batch"]) < 1 or config["batch"] % config["micro_batch"]:
        raise ValueError("batch должен делиться на micro_batch")
    if config["train_n"] < 1 or config["eval_n"] < 2:
        raise ValueError("Проверьте train_n и eval_n")
    return {"steps": n}
