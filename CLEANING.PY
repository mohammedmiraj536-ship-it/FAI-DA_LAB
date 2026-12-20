from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
import time

import numpy as np
import pandas as pd


DATA_FILE = Path(__file__).resolve().parent / "titanic.csv"
CLEANED_FILE = Path(__file__).resolve().parent / "cleaned_titanic.csv"
RESULTS_FILE = Path(__file__).resolve().parent / "analysis_results.txt"


def main() -> int:
    """Load, inspect, clean, analyze, and save the Titanic data."""
    report_lines: list[str] = []

    def show(text: str = "") -> None:
        """Print a result and keep the same text for the report file."""
        print(text)
        report_lines.append(text)

    try:
        if not DATA_FILE.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {DATA_FILE}. Place titanic.csv beside this script."
            )

        # Load the CSV file into a Pandas DataFrame.
        df = pd.read_csv(DATA_FILE)
        required_columns = {
            "PassengerId", "Survived", "Pclass", "Sex", "Age",
            "SibSp", "Parch", "Fare", "Cabin", "Embarked",
        }
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            missing_list = ", ".join(sorted(missing_columns))
            raise ValueError(f"The Titanic CSV is missing required columns: {missing_list}")

        show("========== DATA CLEANING & MANIPULATION WITH NUMPY AND PANDAS ==========")
        show(f"Dataset file: {DATA_FILE.name}")
        show(f"Rows loaded: {len(df)}")

        # Inspect the original dataset before changing any values.
        show("\n========== ORIGINAL DATASET ==========")
        show("\nFirst 5 rows:")
        show(df.head().to_string(index=False))
        show("\nLast 5 rows:")
        show(df.tail().to_string(index=False))

        show("\nDataset information:")
        info_buffer = StringIO()
        with redirect_stdout(info_buffer):
            df.info()
        show(info_buffer.getvalue().rstrip())

        show("\nDataset shape:")
        show(str(df.shape))
        show("\nColumn names:")
        show(str(df.columns.tolist()))
        show("\nStatistical description:")
        show(df.describe().to_string())

        show("\nMissing values before cleaning:")
        show(df.isnull().sum().to_string())

        # Count and remove complete duplicate records.
        duplicate_count_before = int(df.duplicated().sum())
        df = df.drop_duplicates()
        duplicate_count_after = int(df.duplicated().sum())
        show("\nDuplicate records before cleaning:")
        show(str(duplicate_count_before))
        show("Duplicate records after drop_duplicates():")
        show(str(duplicate_count_after))

        # Make numeric columns numeric before filling any missing values.
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
        df["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")

        # Fill numeric gaps with medians and categorical gaps with suitable values.
        df["Age"] = df["Age"].fillna(df["Age"].median())
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode().iloc[0])
        df["Cabin"] = df["Cabin"].fillna("Unknown")

        # Convert integer-like columns to integer types and categories to category types.
        for column in ("PassengerId", "Survived", "Pclass", "SibSp", "Parch"):
            df[column] = df[column].astype("int64")
        df["Sex"] = df["Sex"].astype("category")
        df["Embarked"] = df["Embarked"].astype("category")

        show("\nMissing values after cleaning:")
        show(df.isnull().sum().to_string())
        show("\nData types after cleaning:")
        show(df.dtypes.to_string())
        show("\nNo date column is present in this Titanic dataset, so to_datetime() is not applicable.")

        # Filter passengers by age and fare.
        adult_high_fare = df.loc[(df["Age"] >= 18) & (df["Fare"] >= 50)]
        show("\n========== FILTERING ==========")
        show("Passengers aged 18 or older with fares of at least 50:")
        show(f"Matching passenger count: {len(adult_high_fare)}")
        show(adult_high_fare.head(10).to_string(index=False))

        # Sort by fare from highest to lowest.
        sorted_by_fare = df.sort_values("Fare", ascending=False)
        show("\n========== TOP 10 PASSENGERS SORTED BY FARE (HIGH TO LOW) ==========")
        show(sorted_by_fare.head(10).to_string(index=False))

        # Count passengers for each gender and passenger class combination.
        gender_class_counts = (
            df.groupby(["Sex", "Pclass"], observed=False)
            .size()
            .rename("passenger_count")
            .reset_index()
        )
        show("\n========== PASSENGER COUNTS BY GENDER AND CLASS ==========")
        show(gender_class_counts.to_string(index=False))

        # Calculate the requested summary statistics for each gender/class group.
        group_summary = (
            df.groupby(["Sex", "Pclass"], observed=False)
            .agg(
                mean_age=("Age", "mean"),
                average_fare=("Fare", "mean"),
                survival_rate=("Survived", "mean"),
                passenger_count=("PassengerId", "count"),
            )
            .reset_index()
        )
        group_summary[["mean_age", "average_fare", "survival_rate"]] = (
            group_summary[["mean_age", "average_fare", "survival_rate"]].round(3)
        )
        show("\n========== GROUPED AGGREGATION BY GENDER AND CLASS ==========")
        show("Survival rate is the mean of the Survived column (1 = survived, 0 = did not survive).")
        show(group_summary.to_string(index=False))

        # Compare vectorized NumPy squaring with an equivalent explicit Python loop.
        ages = df["Age"].to_numpy(dtype=float)
        age_list = ages.tolist()
        repetitions = 1000

        vectorized_squares = np.empty(0, dtype=float)
        loop_squares: list[float] = []

        vector_start = time.perf_counter()
        for _ in range(repetitions):
            vectorized_squares = np.square(ages)
        vectorized_seconds = time.perf_counter() - vector_start

        loop_start = time.perf_counter()
        for _ in range(repetitions):
            loop_squares = []
            for age in age_list:
                loop_squares.append(age * age)
        loop_seconds = time.perf_counter() - loop_start

        results_match = bool(np.allclose(vectorized_squares, loop_squares))
        show("\n========== NUMPY VECTORIZATION VS PYTHON LOOP ==========")
        show(f"Passenger ages squared (NumPy, first 10): {vectorized_squares[:10].tolist()}")
        show(f"Passenger ages squared (Python loop, first 10): {loop_squares[:10]}")
        show(f"Both methods produce matching results: {results_match}")
        show(f"Timing repetitions: {repetitions}")
        show(f"NumPy vectorized time: {vectorized_seconds:.6f} seconds")
        show(f"Python for-loop time: {loop_seconds:.6f} seconds")
        if vectorized_seconds > 0:
            show(f"Loop / NumPy time ratio: {loop_seconds / vectorized_seconds:.2f}x")

        # Save the cleaned data and all displayed analysis results.
        df.to_csv(CLEANED_FILE, index=False)
        report_lines.extend(
            [
                "",
                f"Cleaned dataset saved to: {CLEANED_FILE.name}",
                f"Analysis results saved to: {RESULTS_FILE.name}",
            ]
        )
        RESULTS_FILE.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        print(f"\nCleaned dataset saved to: {CLEANED_FILE.name}")
        print(f"Analysis results saved to: {RESULTS_FILE.name}")
        return 0
    except (OSError, pd.errors.ParserError, ValueError, IndexError) as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
