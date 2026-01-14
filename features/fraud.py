# features/fraud.py
import streamlit as st
from helpers.gcs_loader import load_parquet_from_gcs
import pandas as pd

def generate_fraud_data(df: pd.DataFrame):
    df['order_value'] = df['payment_value']
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    df = df.sort_values(['customer_unique_id', 'order_purchase_timestamp'])
    df['order_sequence'] = df.groupby('customer_unique_id').cumcount() + 1

    first = df[df['order_sequence'] == 1].copy()
    repeat = df[df['order_sequence'] >= 2].copy()

    comp = repeat.merge(
        first[['customer_unique_id', 'order_value', 'customer_zip_code_prefix']],
        on='customer_unique_id',
        suffixes=('_current', '_first')
    )

    comp['value_ratio'] = comp['order_value_current'] / (comp['order_value_first'] + 1)
    comp['different_zip'] = (
        comp['customer_zip_code_prefix_current'] != comp['customer_zip_code_prefix_first']
    )

    comp['fraud_score'] = 0
    comp.loc[(comp['value_ratio'] >= 5) & comp['different_zip'], 'fraud_score'] = 100
    comp.loc[comp['value_ratio'] >= 5, 'fraud_score'] = comp['fraud_score'].combine(75, max)
    comp.loc[(3 <= comp['value_ratio']) & (comp['value_ratio'] < 5) & comp['different_zip'], 'fraud_score'] = 50

    fraud = comp[comp['fraud_score'] >= 75].copy()
    fraud['risk_level'] = pd.cut(
        fraud['fraud_score'],
        bins=[0, 80, 99, 100],
        labels=['High Risk', 'Very High Risk', 'Critical Risk'],
        include_lowest=True
    )
    return fraud

def render_fraud_detection(container):
    df_raw = load_parquet_from_gcs(
        bucket_name="bdabi-group7",
        blob_name="preprocessed/preprocessed.parquet"
    )
    df_fraud = generate_fraud_data(df_raw)

    with container:
        st.title("Fraud & Anomaly Order Detection")
        st.metric("Total Fraud Cases", f"{len(df_fraud):,}")

        st.markdown("### 🔍 Search Customer")
        search_query = st.text_input("Search customer ID", placeholder="e.g. 7da1, abc, 123")

        if search_query:
            matches = df_fraud[
                df_fraud["customer_unique_id"].astype(str)
                .str.contains(search_query, case=False, na=False)
            ].head(20)

            if matches.empty:
                st.warning("❌ No matching customers found.")
            else:
                selected_cid = st.selectbox(
                    "Select customer",
                    matches["customer_unique_id"].unique()
                )

                cust_rows = df_fraud[df_fraud["customer_unique_id"] == selected_cid]

                st.markdown("### 🧾 Fraud Details for Selected Customer")
                st.dataframe(
                    cust_rows[[
                        "order_id", "order_value_current", "order_value_first",
                        "value_ratio", "different_zip", "risk_level"
                    ]],
                    use_container_width=True
                )
                st.info(
                    f"**Total suspicious orders** for `{selected_cid}`: **{len(cust_rows)}**"
                )

        st.markdown("### Top 20 Most Suspicious Orders")
        if not df_fraud.empty:
            top20 = df_fraud.nlargest(20, "value_ratio")[[
                'order_id', 'customer_unique_id',
                'order_value_current', 'order_value_first',
                'value_ratio', 'different_zip', 'risk_level'
            ]]
            st.dataframe(top20, use_container_width=True)
            csv_data = df_fraud.to_csv(index=False)
            st.download_button(
                label="Download Full Fraud Dataset",
                data=csv_data,
                file_name="fraud_cases.csv",
                mime="text/csv"
            )
        else:
            st.warning("No fraud cases found")
