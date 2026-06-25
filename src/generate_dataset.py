from pathlib import Path

from mechanics import build_dataset, ensure_data_dir


def main() -> None:
    data = build_dataset(rows=1800, seed=42)
    output_path = ensure_data_dir() / "stress_strain_dataset.csv"
    data.to_csv(output_path, index=False)
    print(f"Generated {len(data)} samples at {output_path}")


if __name__ == "__main__":
    main()
