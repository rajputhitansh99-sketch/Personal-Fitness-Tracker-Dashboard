from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DEFAULT_CSV_PATH = r"C:\Users\Hitansh\OneDrive\Desktop\Fitness_Tracker.csv"
SAFE_TEXT_RE = re.compile(r"^[A-Za-z0-9 ._-]+$")

NUMERIC_COLUMNS = [
    "Age",
    "Weight (kg)",
    "Height (m)",
    "Max_BPM",
    "Avg_BPM",
    "Resting_BPM",
    "Session_Duration (hours)",
    "Calories_Burned",
]

REQUIRED_COLUMNS = [
    "Age",
    "Gender",
    "Weight (kg)",
    "Height (m)",
    "Max_BPM",
    "Avg_BPM",
    "Resting_BPM",
    "Session_Duration (hours)",
    "Calories_Burned",
    "Workout_Type",
]


def _clean_text(value: Any) -> str:
    """Strip literal/control newline and tab characters and normalize whitespace."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).replace("\\n", " ").replace("\\t", " ").replace("\\r", " ")
    text = re.sub(r"[\r\n\t]+", " ", text)
    return " ".join(text.strip().split())


def _sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula-injection prefixes before CSV export."""
    cleaned = _clean_text(value)
    if cleaned and cleaned[0] in ("=", "+", "-", "@"):
        return "'" + cleaned
    return cleaned


def _validate_label(label: Any, field_name: str, max_len: int = 40) -> str:
    cleaned = _clean_text(label)
    if not cleaned or len(cleaned) > max_len or not SAFE_TEXT_RE.match(cleaned):
        raise ValueError(f"{field_name} must be 1-{max_len} valid characters.")
    return cleaned.title()


def _validate_positive_number(value: Any, field_name: str, upper_bound: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive number.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid number.") from exc
    if not np.isfinite(num) or num <= 0 or num > upper_bound:
        raise ValueError(f"{field_name} must be between 0 and {upper_bound}.")
    return round(num, 2)


class FitnessTracker:
    """OOP dashboard tailored to Fitness_Tracker.csv (10-column workout dataset)."""

    def __init__(
        self,
        csv_path: str | Path = DEFAULT_CSV_PATH,
        output_dir: str | Path = "charts",
    ) -> None:
        self.csv_path = self._resolve_csv_path(csv_path)
        self.output_dir = self._resolve_output_dir(output_dir)
        self.df = self._load_and_clean_csv()

    @staticmethod
    def _resolve_csv_path(csv_path: str | Path) -> Path:
        resolved = Path(csv_path).expanduser().resolve()
        if resolved.suffix.lower() != ".csv":
            raise ValueError("Dataset must use the .csv extension.")
        return resolved

    @staticmethod
    def _resolve_output_dir(output_dir: str | Path) -> Path:
        base = Path.cwd().resolve()
        target = Path(output_dir).expanduser()
        resolved = target.resolve() if target.is_absolute() else (base / target).resolve()
        if resolved != base and base not in resolved.parents:
            raise ValueError("Output directory must stay within the project directory.")
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def _empty_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            columns=REQUIRED_COLUMNS + ["Duration_Minutes", "Calories_per_Minute"]
        )

    def _load_and_clean_csv(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            return self._empty_dataframe()

        try:
            raw = pd.read_csv(self.csv_path, dtype=str)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
            return self._empty_dataframe()

        if raw.empty:
            return self._empty_dataframe()

        missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
        if missing:
            raise ValueError(f"Dataset missing required columns: {', '.join(missing)}")

        df = raw[REQUIRED_COLUMNS].copy()
        for col in NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col].map(_clean_text), errors="coerce")

        df["Gender"] = df["Gender"].map(_clean_text).replace("", np.nan).str.title()
        df["Workout_Type"] = (
            df["Workout_Type"].map(_clean_text).replace("", np.nan).str.title()
        )

        valid_mask = (
            df["Workout_Type"].notna()
            & df["Session_Duration (hours)"].notna()
            & np.isfinite(df["Session_Duration (hours)"])
            & (df["Session_Duration (hours)"] > 0)
            & (df["Session_Duration (hours)"] <= 24)
            & df["Calories_Burned"].notna()
            & np.isfinite(df["Calories_Burned"])
            & (df["Calories_Burned"] > 0)
            & (df["Calories_Burned"] <= 20000)
        )
        df = df.loc[valid_mask].copy().reset_index(drop=True)
        if df.empty:
            return self._empty_dataframe()

        df["Duration_Minutes"] = np.round(df["Session_Duration (hours)"] * 60.0, 2)
        df["Calories_per_Minute"] = np.round(
            df["Calories_Burned"] / df["Duration_Minutes"], 2
        )
        return df

    def save_dataset(self) -> None:
        if self.df.empty:
            self._empty_dataframe()[REQUIRED_COLUMNS].to_csv(self.csv_path, index=False)
            return

        export_df = self.df[REQUIRED_COLUMNS].copy()
        for col in ("Gender", "Workout_Type"):
            export_df[col] = export_df[col].fillna("").map(_sanitize_csv_cell)
        export_df.to_csv(self.csv_path, index=False)

    def log_activity(
        self,
        activity_type: str,
        duration: float,
        calories: float,
        age: float = 30.0,
        gender: str = "Female",
        weight_kg: float = 65.0,
        height_m: float = 1.70,
        max_bpm: float = 180.0,
        avg_bpm: float = 145.0,
        resting_bpm: float = 65.0,
        persist: bool = True,
    ) -> dict[str, Any]:
        workout = _validate_label(activity_type, "Workout_Type")
        gender_clean = _validate_label(gender, "Gender", max_len=20)
        dur_hours = _validate_positive_number(duration, "Session_Duration (hours)", 24.0)
        cal = _validate_positive_number(calories, "Calories_Burned", 20000.0)
        dur_min = round(dur_hours * 60.0, 2)

        row = {
            "Age": _validate_positive_number(age, "Age", 120.0),
            "Gender": gender_clean,
            "Weight (kg)": _validate_positive_number(weight_kg, "Weight (kg)", 400.0),
            "Height (m)": _validate_positive_number(height_m, "Height (m)", 3.0),
            "Max_BPM": _validate_positive_number(max_bpm, "Max_BPM", 250.0),
            "Avg_BPM": _validate_positive_number(avg_bpm, "Avg_BPM", 240.0),
            "Resting_BPM": _validate_positive_number(resting_bpm, "Resting_BPM", 160.0),
            "Session_Duration (hours)": dur_hours,
            "Calories_Burned": cal,
            "Workout_Type": workout,
            "Duration_Minutes": dur_min,
            "Calories_per_Minute": round(cal / dur_min, 2),
        }
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        if persist:
            self.save_dataset()
        return row

    def calculate_metrics(self) -> dict[str, Any]:
        if self.df.empty:
            return {
                "total_sessions": 0,
                "total_calories": 0.0,
                "avg_calories": 0.0,
                "median_calories": 0.0,
                "std_calories": 0.0,
                "avg_duration_hours": 0.0,
                "median_duration_hours": 0.0,
                "std_duration_hours": 0.0,
                "pct_improvement_calories": 0.0,
                "workout_frequency": {},
            }

        calories = self.df["Calories_Burned"].to_numpy(dtype=float)
        durations = self.df["Session_Duration (hours)"].to_numpy(dtype=float)
        mid = len(calories) // 2
        if mid > 0 and np.mean(calories[:mid]) > 0:
            pct_change = ((np.mean(calories[mid:]) - np.mean(calories[:mid])) / np.mean(calories[:mid])) * 100.0
        else:
            pct_change = 0.0

        return {
            "total_sessions": int(len(self.df)),
            "total_calories": round(float(np.sum(calories)), 2),
            "avg_calories": round(float(np.mean(calories)), 2),
            "median_calories": round(float(np.median(calories)), 2),
            "std_calories": round(float(np.std(calories, ddof=1)) if len(calories) > 1 else 0.0, 2),
            "avg_duration_hours": round(float(np.mean(durations)), 3),
            "median_duration_hours": round(float(np.median(durations)), 3),
            "std_duration_hours": round(float(np.std(durations, ddof=1)) if len(durations) > 1 else 0.0, 3),
            "pct_improvement_calories": round(float(pct_change), 2),
            "workout_frequency": self.df["Workout_Type"].value_counts().to_dict(),
        }

    def filter_activities(self, condition: dict[str, Any] | str) -> pd.DataFrame:
        if self.df.empty:
            return self._empty_dataframe()

        if isinstance(condition, str):
            target = _validate_label(condition, "Workout_Type")
            return self.df[self.df["Workout_Type"] == target].copy().reset_index(drop=True)

        if not isinstance(condition, dict):
            raise ValueError("Condition must be a dict or Workout_Type string.")

        out = self.df.copy()
        if condition.get("workout_type") or condition.get("activity_type"):
            raw_type = condition.get("workout_type") or condition.get("activity_type")
            target = _validate_label(raw_type, "Workout_Type")
            out = out[out["Workout_Type"] == target]

        if condition.get("gender"):
            target_gender = _validate_label(condition["gender"], "Gender", max_len=20)
            out = out[out["Gender"] == target_gender]

        if condition.get("min_calories") is not None:
            min_cal = _validate_positive_number(condition["min_calories"], "min_calories", 20000.0)
            out = out[out["Calories_Burned"] >= min_cal]

        return out.reset_index(drop=True)

    def generate_report(self) -> str:
        if self.df.empty:
            return "=== Personal Fitness Tracker Report ===\nNo valid records found."

        metrics = self.calculate_metrics()
        grouped = (
            self.df.groupby("Workout_Type", as_index=False)
            .agg(
                Sessions=("Calories_Burned", "count"),
                Total_Hours=("Session_Duration (hours)", "sum"),
                Total_Calories=("Calories_Burned", "sum"),
                Avg_Cal_Per_Min=("Calories_per_Minute", "mean"),
            )
            .sort_values("Total_Calories", ascending=False)
        )

        lines = [
            "=== Personal Fitness Tracker Report ===",
            f"Total Sessions         : {metrics['total_sessions']}",
            f"Total Calories Burned  : {metrics['total_calories']:.2f}",
            f"Calories (Mean/Med/SD) : {metrics['avg_calories']:.2f} / {metrics['median_calories']:.2f} / {metrics['std_calories']:.2f}",
            f"Duration hr (Mean/Med) : {metrics['avg_duration_hours']:.3f} / {metrics['median_duration_hours']:.3f}",
            f"2H vs 1H Calorie Trend : {metrics['pct_improvement_calories']:+.2f}%",
            "",
            grouped.round(2).to_string(index=False),
        ]
        return "\n".join(lines)

    def visualize(self, show: bool = True, save: bool = False) -> dict[str, Path]:
        if self.df.empty:
            return {}

        sns.set_theme(style="whitegrid")
        saved: dict[str, Path] = {}

        # 1. Bar Chart: Total time spent per Workout_Type
        by_type = (
            self.df.groupby("Workout_Type")["Session_Duration (hours)"]
            .sum()
            .sort_values(ascending=False)
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=by_type.index, y=by_type.values, ax=ax, palette="viridis")
        ax.set_title("Total Time Spent per Workout Type")
        ax.set_xlabel("Workout Type")
        ax.set_ylabel("Session Duration (Hours)")
        plt.tight_layout()
        if save:
            bar_path = self.output_dir / "bar_time_by_workout.png"
            fig.savefig(bar_path, dpi=150)
            saved["bar"] = bar_path
        if show:
            plt.show()
        plt.close(fig)

        # 2. Line Graph: Rolling average calories burned ordered by session duration
        ordered = self.df.sort_values("Session_Duration (hours)").reset_index(drop=True)
        rolling_cal = ordered["Calories_Burned"].rolling(window=50, min_periods=1).mean()
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(ordered.index, rolling_cal, linewidth=2, label="50-Session Rolling Avg Calories")
        ax.set_title("Calories Burned Trend (Ordered by Duration)")
        ax.set_xlabel("Session Index (Sorted by Duration)")
        ax.set_ylabel("Calories Burned")
        ax.legend(loc="best")
        plt.tight_layout()
        if save:
            line_path = self.output_dir / "line_calories_trend.png"
            fig.savefig(line_path, dpi=150)
            saved["line"] = line_path
        if show:
            plt.show()
        plt.close(fig)

        # 3. Pie Chart: Percentage distribution of Workout_Type
        counts = self.df["Workout_Type"].value_counts()
        fig, ax = plt.subplots(figsize=(7, 7))
        wedges, _, _ = ax.pie(
            counts.values, labels=counts.index, autopct="%1.1f%%", startangle=140
        )
        ax.set_title("Workout Type Distribution (%)")
        ax.legend(wedges, counts.index, title="Workouts", loc="best")
        plt.tight_layout()
        if save:
            pie_path = self.output_dir / "pie_workout_distribution.png"
            fig.savefig(pie_path, dpi=150)
            saved["pie"] = pie_path
        if show:
            plt.show()
        plt.close(fig)

        # 4. Heatmap: Correlation across numeric workout & biometric columns
        corr_cols = [
            "Age",
            "Weight (kg)",
            "Height (m)",
            "Max_BPM",
            "Avg_BPM",
            "Resting_BPM",
            "Session_Duration (hours)",
            "Calories_Burned",
            "Calories_per_Minute",
        ]
        if len(self.df) >= 2:
            fig, ax = plt.subplots(figsize=(9, 7))
            sns.heatmap(
                self.df[corr_cols].corr(),
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                ax=ax,
            )
            ax.set_title("Correlation Heatmap: Biometrics, Duration & Calories")
            plt.tight_layout()
            if save:
                heatmap_path = self.output_dir / "heatmap_correlation.png"
                fig.savefig(heatmap_path, dpi=150)
                saved["heatmap"] = heatmap_path
            if show:
                plt.show()
            plt.close(fig)

        return saved


def _prompt_menu(tracker: FitnessTracker, show: bool = True, save: bool = False) -> None:
    while True:
        print("\n=== Personal Fitness Tracker Dashboard ===")
        print("1. Log Workout Session")
        print("2. View Metrics")
        print("3. Filter Workouts")
        print("4. Generate Report")
        print("5. Generate Visualizations")
        print("6. Exit")

        try:
            choice = input("Select an option (1-6): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting cleanly.")
            break

        if choice == "1":
            try:
                workout = input("Workout type (Strength, Cardio, Yoga, HIIT): ")
                duration = input("Session duration (hours): ")
                calories = input("Calories burned: ")
                entry = tracker.log_activity(workout, duration, calories)
                print(f"Logged: {entry['Workout_Type']} ({entry['Calories_Burned']} kcal)")
            except ValueError as exc:
                print(f"Input error: {exc}")
        elif choice == "2":
            for k, v in tracker.calculate_metrics().items():
                print(f"{k}: {v}")
        elif choice == "3":
            workout = input("Workout type to filter: ")
            try:
                result = tracker.filter_activities({"workout_type": workout})
                print(result.head(20).to_string(index=False) if not result.empty else "No rows.")
            except ValueError as exc:
                print(f"Filter error: {exc}")
        elif choice == "4":
            print("\n" + tracker.generate_report())
        elif choice == "5":
            if tracker.df.empty:
                print("No valid records found to visualize.")
            else:
                saved = tracker.visualize(show=show, save=save)
                for name, path in saved.items():
                    print(f"Saved {name}: {path}")
                if show and not save:
                    print("Displayed plots.")
        elif choice == "6":
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Personal Fitness Tracker Dashboard")
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Path to Fitness_Tracker.csv")
    parser.add_argument("--output-dir", default="charts", help="Output folder for charts")
    parser.add_argument("--non-interactive", action="store_true", help="Run report & charts once")
    parser.add_argument("--no-show", action="store_true", help="Do not display Matplotlib windows")
    parser.add_argument("--save", action="store_true", help="Save charts as PNG files")
    args = parser.parse_args()

    show = not args.no_show
    save = args.save

    try:
        tracker = FitnessTracker(csv_path=args.csv, output_dir=args.output_dir)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return

    if args.non_interactive:
        print(tracker.generate_report())
        saved = tracker.visualize(show=show, save=save)
        for name, path in saved.items():
            print(f"Saved {name}: {path}")
        return

    _prompt_menu(tracker, show=show, save=save)


if __name__ == "__main__":
    main()