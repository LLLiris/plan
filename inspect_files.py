import pandas as pd
import os

source_dir = r"d:\Agent_Plan\source"
files = [
    "元NFR_meta_product_20260228.xlsx",
    "公告_notice_20260228.xlsx",
    "品牌馆_t_store_20260228.xlsx",
    "日历_platform_activity_20260228.xlsx",
    "权益_privilege_template_20260228.xlsx",
]

for fname in files:
    fpath = os.path.join(source_dir, fname)
    print("=" * 100)
    print(f"FILE: {fname}")
    print("=" * 100)
    
    if not os.path.exists(fpath):
        print(f"  *** FILE NOT FOUND ***\n")
        continue
    
    xls = pd.ExcelFile(fpath, engine="openpyxl")
    print(f"Sheet names: {xls.sheet_names}\n")
    
    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)
        print(f"--- Sheet: '{sheet}' ---")
        print(f"Rows: {len(df)}  |  Columns: {len(df.columns)}")
        print(f"\nColumn headers and dtypes:")
        for i, (col, dtype) in enumerate(zip(df.columns, df.dtypes)):
            null_count = df[col].isnull().sum()
            print(f"  [{i}] {col}  (dtype={dtype}, nulls={null_count}/{len(df)})")
        
        print(f"\nSample data (first 3 rows):")
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 200)
        pd.set_option('display.max_colwidth', 60)
        print(df.head(3).to_string(index=True))
        print()
    
    xls.close()
    print()
