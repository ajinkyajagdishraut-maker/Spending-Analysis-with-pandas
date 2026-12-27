import re
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd

INPUT_CSV = "messy_expenses.csv"   # Replace with exact filename from the Task Kit
OUTPUT_CSV = "cleaned_expenses.csv"

# 1. Load messy data (read as strings first so mixed formats aren't lost)
raw_df = pd.read_csv(INPUT_CSV, dtype=str)
raw_df.columns = [col.strip().lower() for col in raw_df.columns]

if "note" not in raw_df.columns and "description" in raw_df.columns:
    raw_df = raw_df.rename(columns={"description": "note"})

print(f"Raw rows loaded: {len(raw_df)}")
print("Columns:", list(raw_df.columns))


# 2. Cleaning helpers
DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%d %b %Y",
    "%d %B %Y",
)

def parse_mixed_date(value):
    if pd.isna(value):
        return pd.NaT
    text = str(value).strip()
    if not text:
        return pd.NaT
    for fmt in DATE_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(text, fmt))
        except ValueError:
            continue
    return pd.to_datetime(text, errors="coerce")


def clean_amount(value):
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    # Remove currency labels/symbols, commas, and spaces while keeping minus signs
    cleaned = re.sub(r"(?i)(rs\.?|inr|usd|[₹$€£,\s])+", "", text)
    return pd.to_numeric(cleaned, errors="coerce")


def clean_category(value):
    if pd.isna(value):
        return None
    text = " ".join(str(value).strip().split())
    if not text or text.lower() in {"nan", "none", "null", "n/a"}:
        return None
    return text.title()


# Apply cleaning rules
df = raw_df.copy()
df["date"] = df["date"].apply(parse_mixed_date)
df["amount"] = df["amount"].apply(clean_amount)
df["category"] = df["category"].apply(clean_category)

if "note" in df.columns:
    df["note"] = df["note"].fillna("").astype(str).str.strip()
else:
    df["note"] = ""

# Track why rows are dropped
bad_date = df["date"].isna()
bad_amount = df["amount"].isna() | (df["amount"] <= 0)
bad_category = df["category"].isna()

valid_mask = ~(bad_date | bad_amount | bad_category)
clean_df = df.loc[valid_mask, ["date", "category", "amount", "note"]].copy()

dupes_removed = clean_df.duplicated().sum()
clean_df = clean_df.drop_duplicates().sort_values("date").reset_index(drop=True)
clean_df["amount"] = clean_df["amount"].round(2)
clean_df["month"] = clean_df["date"].dt.to_period("M").astype(str)

print(f"Dropped (bad/missing date):     {bad_date.sum()}")
print(f"Dropped (bad/<=0 amount):       {bad_amount.sum()}")
print(f"Dropped (missing category):     {bad_category.sum()}")
print(f"Dropped (exact duplicates):     {dupes_removed}")
print(f"Clean rows remaining:           {len(clean_df)}")


# 3. Group spending by month and by category
monthly_totals = clean_df.groupby("month")["amount"].sum().sort_index().round(2)
category_totals = (
    clean_df.groupby("category")["amount"].sum().sort_values(ascending=False).round(2)
)
category_share = (category_totals / category_totals.sum() * 100).round(2)

print("\n--- Spending by Month ---")
print(monthly_totals.to_string())

print("\n--- Spending by Category ---")
summary_by_cat = pd.DataFrame({"total": category_totals, "share_pct": category_share})
print(summary_by_cat.to_string())


# 4. Chart 1: Monthly total spending
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(monthly_totals.index, monthly_totals.values, color="#3B5BDB", edgecolor="white")
ax.set_title("Monthly Total Spending", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Month")
ax.set_ylabel("Total Spent")
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)
plt.xticks(rotation=45, ha="right")

for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:,.0f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.tight_layout()
fig.savefig("monthly_totals.png", dpi=150)
plt.show()


# 5. Chart 2: Share by category (donut chart with legend to avoid overlapping labels)
fig, ax = plt.subplots(figsize=(8, 6))
wedges, _ = ax.pie(
    category_totals.values,
    startangle=90,
    wedgeprops={"width": 0.45, "edgecolor": "white"},
)
legend_labels = [
    f"{cat}: {total:,.2f} ({pct:.1f}%)"
    for cat, total, pct in zip(category_totals.index, category_totals.values, category_share.values)
]
ax.legend(
    wedges,
    legend_labels,
    title="Categories",
    loc="center left",
    bbox_to_anchor=(1, 0.5),
    frameon=False,
)
ax.set_title("Spending Share by Category", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
fig.savefig("category_share.png", dpi=150, bbox_inches="tight")
plt.show()


# 6. Five plain-language findings (generated dynamically from cleaned data)
grand_total = clean_df["amount"].sum()
avg_expense = clean_df["amount"].mean()
top_month = monthly_totals.idxmax()
top_month_val = monthly_totals.max()
low_month = monthly_totals.idxmin()
low_month_val = monthly_totals.min()
top_cat = category_totals.index[0]
top_cat_pct = category_share.iloc[0]
top_two_pct = category_share.iloc[:2].sum()
smallest_cat = category_totals.index[-1]
smallest_cat_val = category_totals.iloc[-1]
smallest_cat_pct = category_share.iloc[-1]
rows_dropped = len(raw_df) - len(clean_df)

print("\n--- Five Key Findings ---")
print(
    f"1. Across {len(clean_df)} valid expenses "
    f"({clean_df['date'].min():%Y-%m-%d} to {clean_df['date'].max():%Y-%m-%d}), "
    f"total spending was {grand_total:,.2f}, averaging {avg_expense:,.2f} per entry."
)
print(
    f"2. The highest-spending month was {top_month} ({top_month_val:,.2f}), while "
    f"the lowest was {low_month} ({low_month_val:,.2f})."
)
print(
    f"3. {top_cat} was the biggest category, accounting for {top_cat_pct:.1f}% "
    f"of total spending ({category_totals.iloc[0]:,.2f})."
)
print(
    f"4. The top two categories ({', '.join(category_totals.index[:2])}) "
    f"together made up {top_two_pct:.1f}% of all expenses."
)
print(
    f"5. {smallest_cat} was the smallest category at {smallest_cat_val:,.2f} "
    f"({smallest_cat_pct:.1f}%), and data cleaning removed {rows_dropped} "
    f"invalid or duplicate row(s)."
)


# 7. Save cleaned CSV + final sanity checks
export_df = clean_df[["date", "category", "amount", "note"]].copy()
export_df["date"] = export_df["date"].dt.strftime("%Y-%m-%d")
export_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved cleaned data to {OUTPUT_CSV}.")

# Sanity checks
assert not export_df.isna().any().any(), "Cleaned CSV still contains missing values!"
assert (export_df["amount"] > 0).all(), "Amounts must all be positive!"
assert abs(monthly_totals.sum() - category_totals.sum()) < 0.05, "Monthly and category totals mismatch!"
print("All final checks passed!")