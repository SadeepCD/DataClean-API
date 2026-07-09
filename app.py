from flask import Flask, request, jsonify, send_file
import os
import pandas as pd
import numpy as np
import json
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
REPORT_FOLDER = "reports"
CLEANED_FOLDER = "cleaned"
ALLOWED_EXTENSIONS = {"csv"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["REPORT_FOLDER"] = REPORT_FOLDER
app.config["CLEANED_FOLDER"] = CLEANED_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
os.makedirs(CLEANED_FOLDER, exist_ok=True)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def clean_column_name(column_name):
    column_name = str(column_name)
    column_name = column_name.strip()
    column_name = column_name.lower()
    column_name = "_".join(column_name.split())
    return column_name


def convert_numeric_columns(df):
    numeric_columns = []
    text_columns = []

    for column in df.columns:
        converted_column = pd.to_numeric(df[column], errors="coerce")

        total_values = df[column].notna().sum()
        numeric_values = converted_column.notna().sum()

        if total_values > 0 and numeric_values / total_values >= 0.7:
            df[column] = converted_column
            numeric_columns.append(column)
        else:
            text_columns.append(column)

    return df, numeric_columns, text_columns


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "DataClean API is running."
    })


@app.route("/upload", methods=["POST"])
def upload_file():
    try:
        if "file" not in request.files:
            return jsonify({
                "error": "No file uploaded. Use key name: file"
            }), 400

        file = request.files["file"]

        if file.filename == "":
            return jsonify({
                "error": "No selected file"
            }), 400

        if not allowed_file(file.filename):
            return jsonify({
                "error": "Only CSV files are allowed"
            }), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        file.save(filepath)

        # Check empty uploaded file
        if os.path.getsize(filepath) == 0:
            return jsonify({
                "error": "Uploaded CSV file is empty"
            }), 400

        # Read original CSV safely
        try:
            df = pd.read_csv(filepath)
        except pd.errors.EmptyDataError:
            return jsonify({
                "error": "CSV file is empty or has no readable data"
            }), 400
        except pd.errors.ParserError:
            return jsonify({
                "error": "CSV file format is invalid"
            }), 400
        except UnicodeDecodeError:
            return jsonify({
                "error": "CSV file encoding is not supported"
            }), 400

        if df.empty:
            return jsonify({
                "error": "CSV file has no rows"
            }), 400

        # Treat empty spaces as missing values
        df = df.replace(r"^\s*$", pd.NA, regex=True)

        # Original details before cleaning
        original_rows = int(df.shape[0])
        original_columns = int(df.shape[1])
        original_column_names = df.columns.tolist()
        missing_value_count = int(df.isnull().sum().sum())
        duplicate_row_count = int(df.duplicated().sum())
        original_data_types = df.dtypes.astype(str).to_dict()

        # Clean column names
        df.columns = [clean_column_name(col) for col in df.columns]
        cleaned_column_names = df.columns.tolist()

        # Remove duplicate rows
        rows_before_duplicate_removal = int(df.shape[0])
        df = df.drop_duplicates()
        rows_after_duplicate_removal = int(df.shape[0])
        duplicate_rows_removed = rows_before_duplicate_removal - rows_after_duplicate_removal

        # Convert numeric-like columns
        df, numeric_columns, text_columns = convert_numeric_columns(df)

        # Handle missing text values
        text_missing_before = int(df[text_columns].isnull().sum().sum()) if text_columns else 0

        if text_columns:
            df[text_columns] = df[text_columns].fillna("Unknown")

        text_missing_after = int(df[text_columns].isnull().sum().sum()) if text_columns else 0
        text_missing_values_filled = text_missing_before - text_missing_after

        # Use NumPy to handle invalid numeric values like inf and -inf
        invalid_numeric_values_before = 0

        if numeric_columns:
            invalid_numeric_values_before = int(np.isinf(df[numeric_columns]).sum().sum())

            df[numeric_columns] = df[numeric_columns].replace(
                [np.inf, -np.inf],
                np.nan
            )

        # Handle missing numeric values using average value
        numeric_missing_before = int(df[numeric_columns].isnull().sum().sum()) if numeric_columns else 0

        numeric_fill_values = {}

        for column in numeric_columns:
            average_value = df[column].mean()

            if pd.isna(average_value):
                average_value = 0

            df[column] = df[column].fillna(average_value)
            numeric_fill_values[column] = float(average_value)

        numeric_missing_after = int(df[numeric_columns].isnull().sum().sum()) if numeric_columns else 0
        numeric_missing_values_filled = numeric_missing_before - numeric_missing_after

        # Create clean file names safely
        base_filename = os.path.splitext(filename)[0]

        cleaned_filename = f"{base_filename}_cleaned.csv"
        cleaned_path = os.path.join(app.config["CLEANED_FOLDER"], cleaned_filename)
        df.to_csv(cleaned_path, index=False)

        report_filename = f"{base_filename}_summary.json"
        report_path = os.path.join(app.config["REPORT_FOLDER"], report_filename)

        # Create summary report
        summary = {
            "original_file_name": filename,
            "original_rows": original_rows,
            "original_columns": original_columns,
            "original_column_names": original_column_names,
            "cleaned_column_names": cleaned_column_names,

            "missing_value_count_before_cleaning": missing_value_count,

            "duplicate_row_count_found": duplicate_row_count,
            "duplicate_rows_removed": duplicate_rows_removed,
            "rows_after_duplicate_removal": rows_after_duplicate_removal,

            "numeric_columns": numeric_columns,
            "text_columns": text_columns,

            "text_missing_values_before": text_missing_before,
            "text_missing_values_filled": text_missing_values_filled,
            "text_missing_values_after": text_missing_after,

            "invalid_numeric_values_before": invalid_numeric_values_before,
            "invalid_numeric_values_fixed": invalid_numeric_values_before,

            "numeric_missing_values_before": numeric_missing_before,
            "numeric_missing_values_filled": numeric_missing_values_filled,
            "numeric_missing_values_after": numeric_missing_after,
            "numeric_fill_values_used": numeric_fill_values,

            "data_types_before_cleaning": original_data_types,
            "data_types_after_cleaning": df.dtypes.astype(str).to_dict()
        }

        # Save summary report as JSON
        with open(report_path, "w") as report_file:
            json.dump(summary, report_file, indent=4)

        return jsonify({
            "message": "File cleaned successfully.",
            "cleaning_summary": {
                "original_file": filename,
                "original_rows": original_rows,
                "rows_after_cleaning": int(df.shape[0]),
                "duplicates_removed": duplicate_rows_removed,
                "text_missing_values_fixed": text_missing_values_filled,
                "numeric_missing_values_fixed": numeric_missing_values_filled,
                "invalid_numeric_values_fixed": invalid_numeric_values_before
            },
            "cleaned_file_name": cleaned_filename,
            "cleaned_file_download_link": f"http://127.0.0.1:5000/download/cleaned/{cleaned_filename}",
            "report_file_name": report_filename,
            "report_download_link": f"http://127.0.0.1:5000/download/report/{report_filename}",
            "report_view_link": f"http://127.0.0.1:5000/report/{report_filename}",
            "full_summary": summary
        }), 200

    except Exception as error:
        return jsonify({
            "error": "Something went wrong while processing the CSV file",
            "details": str(error)
        }), 500


@app.route("/download/cleaned/<filename>", methods=["GET"])
def download_cleaned_file(filename):
    filename = secure_filename(filename)
    file_path = os.path.join(app.config["CLEANED_FOLDER"], filename)

    if not os.path.exists(file_path):
        return jsonify({
            "error": "Cleaned file not found"
        }), 404

    return send_file(file_path, as_attachment=True)


@app.route("/download/report/<filename>", methods=["GET"])
def download_report_file(filename):
    filename = secure_filename(filename)
    file_path = os.path.join(app.config["REPORT_FOLDER"], filename)

    if not os.path.exists(file_path):
        return jsonify({
            "error": "Report file not found"
        }), 404

    return send_file(file_path, as_attachment=True)


@app.route("/report/<filename>", methods=["GET"])
def view_report(filename):
    filename = secure_filename(filename)
    report_path = os.path.join(app.config["REPORT_FOLDER"], filename)

    if not os.path.exists(report_path):
        return jsonify({
            "error": "Report file not found"
        }), 404

    with open(report_path, "r") as report_file:
        report_data = json.load(report_file)

    return jsonify(report_data), 200


if __name__ == "__main__":
    app.run(debug=True)