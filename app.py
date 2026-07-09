from flask import Flask, render_template, request
import pandas as pd
import numpy as np

app = Flask(__name__)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/clean', methods=['POST'])
def clean_dataset():
    file = request.files['csv_file']

    if file.filename == '':
        return "No file selected"

    # Read CSV file using Pandas
    df = pd.read_csv(file)

    # Store original details
    original_rows = df.shape[0]
    original_columns = df.shape[1]
    missing_before = df.isnull().sum().sum()
    duplicates_before = df.duplicated().sum()

    # 1. Clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )

    # 2. Remove duplicate rows
    df = df.drop_duplicates()

    # 3. Fill missing numeric values with mean
    numeric_columns = df.select_dtypes(include=[np.number]).columns

    for column in numeric_columns:
        df[column] = df[column].fillna(df[column].mean())

    # 4. Fill missing text values with "Unknown"
    text_columns = df.select_dtypes(include=['object']).columns

    for column in text_columns:
        df[column] = df[column].fillna("Unknown")

    # Store cleaned details
    cleaned_rows = df.shape[0]
    cleaned_columns = df.shape[1]
    missing_after = df.isnull().sum().sum()
    duplicates_after = df.duplicated().sum()

    # Show first 10 rows as HTML table
    table = df.head(10).to_html(classes='data-table', index=False)

    return render_template(
        'result.html',
        table=table,
        original_rows=original_rows,
        original_columns=original_columns,
        cleaned_rows=cleaned_rows,
        cleaned_columns=cleaned_columns,
        missing_before=missing_before,
        missing_after=missing_after,
        duplicates_before=duplicates_before,
        duplicates_after=duplicates_after
    )


if __name__ == '__main__':
    app.run(debug=True)