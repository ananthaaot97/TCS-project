# FactoryGuard AI

**AI-Powered Production Disruption Early Warning and Decision Support System**

## Step 1: Project Initialization and Data Management

This stage establishes the reliable data management foundation for FactoryGuard AI. It provides schema validation, safe CSV ingestion (for both file paths and Streamlit uploads), non-destructive data cleaning, structured data quality auditing, descriptive dataset summaries, and realistic sample manufacturing data generation.

> **Scope Note:** Step 1 covers data ingestion, validation, cleaning, and auditing only. Risk scoring, predictive AI engines, and the full interactive dashboard are planned for subsequent steps.

## Folder Structure

```text
FactoryGuard-AI/
├── app.py                     # Minimal Step 1 Streamlit data verification entry point
├── requirements.txt           # Python package dependencies
├── README.md                  # Project and Step 1 documentation
├── data/
│   └── sample_factory_data.csv # 30-machine sample dataset across healthy & disrupted states
├── modules/
│   ├── __init__.py            # Public exports for modules.data_manager
│   └── data_manager.py        # Core data generation, loading, validation, cleaning & auditing
└── tests/
    └── test_data_manager.py   # Unit test suite for data_manager.py
```

## Dataset Columns

| Column | Type | Validation Rules |
| --- | --- | --- |
| `machine_id` | String | Required, non-empty, unique machine identifier |
| `production_line` | String | Required, non-empty production line identifier (e.g., `Line-A`) |
| `temperature` | Numeric | Must be numeric and within configurable plausible range (default `-10.0` to `200.0` °C) |
| `vibration` | Numeric | Must be numeric and `>= 0` |
| `machine_status` | String | Must be one of `Running`, `Idle`, `Maintenance`, `Stopped`, `Down` |
| `maintenance_days_overdue` | Numeric | Must be numeric and `>= 0` |
| `material_stock` | Numeric | Must be numeric and `>= 0` |
| `material_required` | Numeric | Must be numeric and `>= 0` |
| `defect_percentage` | Numeric | Must be numeric and between `0` and `100` (inclusive) |
| `workers_available` | Numeric | Must be numeric and `>= 0` |
| `workers_required` | Numeric | Must be numeric and `>= 0` |
| `production_output` | Numeric | Must be numeric and `>= 0` |
| `production_target` | Numeric | Must be numeric and `>= 0` |

## Installation

From inside `FactoryGuard-AI/`:

```bash
pip install -r requirements.txt
```

## Running Tests

From inside `FactoryGuard-AI/`:

```bash
python -m pytest -v
```

## Using `data_manager.py`

```python
from modules.data_manager import (
    DEFAULT_SAMPLE_DATA_PATH,
    ValidationConfig,
    check_data_quality,
    clean_factory_data,
    generate_sample_data,
    get_data_summary,
    load_factory_data,
    validate_factory_data,
)

# 1. Load sample CSV (or pass a Streamlit UploadedFile / BytesIO / Path)
raw_df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)

# 2. Validate required columns
schema_result = validate_factory_data(raw_df)
if not schema_result["is_valid"]:
    raise ValueError(schema_result["errors"])

# 3. Audit raw data quality (missing values, duplicates, invalid types/ranges)
config = ValidationConfig(temp_min=-10.0, temp_max=200.0)
quality_report = check_data_quality(raw_df, config=config)

# 4. Clean dataset safely without fabricating missing sensor readings
cleaned_df, cleaning_report = clean_factory_data(
    raw_df, config=config, return_report=True
)

# 5. Compute descriptive summary statistics
summary = get_data_summary(cleaned_df)

# Optional: Generate a synthetic dataset programmatically
synthetic_df = generate_sample_data(num_machines=30, seed=42)
```

## Running the Step 1 Verification App

From inside `FactoryGuard-AI/`:

```bash
python -m streamlit run app.py
```
