"""Print the numbers in the README: ``python benchmarks/run.py``."""

from measurements import information_loss, raw_sample_tokens, vehicle_day, whole_day_tokens


def print_table(title: str, header: list[str], rows: list[list[str]]) -> None:
    print(f"\n{title}\n")
    for row in [header, ["---"] * len(header), *rows]:
        print(f"| {' | '.join(row)} |")


def main() -> None:
    print_table(
        "Information lost, 1,000-token timeline, mean of 5 seeds (NRMSE)",
        ["data", "fixed buckets", "timezoom"],
        [[name, f"{fixed:.3f}", f"{ours:.3f}"] for name, (fixed, ours) in information_loss().items()],
    )
    print_table(
        "Whole vehicle day, 167,400 samples (o200k_base)",
        ["format", "tokens"],
        [[name, f"{tokens:,}"] for name, tokens in whole_day_tokens().items()],
    )
    one = raw_sample_tokens(["pack_voltage"])
    six = raw_sample_tokens(list(vehicle_day.make().columns))
    print_table(
        "300 exact samples per signal (o200k_base)",
        ["format", "1 signal", "6 signals"],
        [[name, f"{one[name]:,}", f"{six[name]:,}"] for name in one],
    )


if __name__ == "__main__":
    main()
