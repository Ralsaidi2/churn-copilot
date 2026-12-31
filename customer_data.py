"""Customer data page: every customer in a searchable table."""

import streamlit as st

from scoring import CUSTOMERS, HISTORICAL_NOTE, score_everyone

# Table - risk first, then the raw columns, highest risk on top
risk = score_everyone()[["leave_in_100", "level"]]
table = risk.join(CUSTOMERS.drop(columns="tenure_group"))
table["SeniorCitizen"] = table["SeniorCitizen"].map({0: "No", 1: "Yes"})

# Headings - a space between words, such as Senior Citizen
table.columns = table.columns.str.replace(r"([a-z])([A-Z])", r"\1 \2", regex=True)

st.set_page_config(layout="wide")
st.header("Customer data")
st.caption(HISTORICAL_NOTE)

# Search - any part of a customer ID
search = st.text_input("Search by customer ID", placeholder="For example 1452 or KIOVK")
matches = table[table.index.str.contains(search.strip(), case=False, regex=False)]

st.caption(f"{len(matches):,} of {len(table):,} customers")
st.dataframe(
    matches,
    column_config={
        "customerID": "Customer ID",
        "leave_in_100": "Leave in 100",
        "level": "Risk Level",
        "gender": "Gender",
        "tenure": "Months With Us",
        "Monthly Charges": st.column_config.NumberColumn(format="$%.2f"),
        "Total Charges": st.column_config.NumberColumn(format="$%.2f"),
    },
)
