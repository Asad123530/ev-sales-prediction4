from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="EV Sales App", layout="wide")

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# load the saved models and data
@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "ev_sales_model.pkl")


bundle = load_bundle()
models = bundle["models"]
scores = bundle["scores"]
best = bundle["best"]
options = bundle["options"]
cuts = bundle["cuts"]
data = pd.DataFrame(bundle["data"])
FEATURES = bundle["features"]
FEATURES_REV = bundle["features_rev"]


def predict_units(frame, name):
    return np.clip(models["units"][name].predict(frame[FEATURES]), 0, None)


def predict_revenue(frame, name):
    # the revenue models were trained on log(revenue)
    return np.exp(models["revenue"][name].predict(frame[FEATURES_REV]))


def demand_level(units):
    if units <= cuts["q33"]:
        return "Low"
    if units <= cuts["q66"]:
        return "Medium"
    return "High"


def money(x):
    if x >= 1e9:
        return f"${x / 1e9:.2f}B"
    if x >= 1e6:
        return f"${x / 1e6:.2f}M"
    return f"${x:,.0f}"


def model_picker(label, task):
    names = list(models[task].keys())
    return st.selectbox(label, names, index=names.index(best[task]))


page = st.sidebar.radio("Menu", ["Dashboard", "Predict Sales", "Region and Vehicle",
                                 "Compare Brands and Regions", "Model Comparison"])

# ---------------------------------------------------------------- Dashboard
if page == "Dashboard":
    st.title("EV Sales Dashboard")

    region = st.sidebar.multiselect("Region", options["Region"], default=options["Region"])
    brand = st.sidebar.multiselect("Brand", options["Brand"], default=options["Brand"])
    df = data[data["Region"].isin(region) & data["Brand"].isin(brand)]

    if df.empty:
        st.write("No records for this selection.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total units sold", f"{df['Units_Sold'].sum():,}")
    c2.metric("Total revenue", money(df["Revenue"].sum()))
    c3.metric("Average units per record", f"{df['Units_Sold'].mean():.1f}")
    c4.metric("Number of records", len(df))

    col1, col2 = st.columns(2)
    monthly = df.groupby("Date", as_index=False)["Units_Sold"].sum()
    col1.plotly_chart(px.line(monthly, x="Date", y="Units_Sold", title="Units sold per month"),
                      width="stretch")
    by_region = df.groupby("Region", as_index=False)["Units_Sold"].sum()
    col2.plotly_chart(px.bar(by_region, x="Region", y="Units_Sold", title="Units sold by region"),
                      width="stretch")

    col1, col2 = st.columns(2)
    by_brand = df.groupby("Brand", as_index=False)["Revenue"].sum()
    col1.plotly_chart(px.bar(by_brand, x="Brand", y="Revenue", title="Revenue by brand"),
                      width="stretch")
    by_type = df.groupby("Vehicle_Type", as_index=False)["Units_Sold"].sum()
    col2.plotly_chart(px.pie(by_type, names="Vehicle_Type", values="Units_Sold",
                             title="Units sold by vehicle type"), width="stretch")

    df = df.copy()
    df["Demand"] = df["Units_Sold"].apply(demand_level)
    demand = df.groupby(["Region", "Demand"]).size().reset_index(name="Records")
    st.plotly_chart(px.bar(demand, x="Region", y="Records", color="Demand",
                           category_orders={"Demand": ["Low", "Medium", "High"]},
                           title="High, medium and low demand by region"), width="stretch")

    with st.expander("Show data"):
        st.dataframe(df.drop(columns=["Month", "Demand"]))

# ------------------------------------------------------------ Predict Sales
elif page == "Predict Sales":
    st.title("Predict Sales")
    st.write("Enter the details of a sale record.")

    c1, c2, c3 = st.columns(3)
    region = c1.selectbox("Region", options["Region"])
    brand = c2.selectbox("Brand", options["Brand"])
    model = c3.selectbox("Model", options["Model"])
    vtype = c1.selectbox("Vehicle type", options["Vehicle_Type"])
    segment = c2.selectbox("Customer segment", options["Customer_Segment"])
    fast = c3.selectbox("Fast charging", options["Fast_Charging_Option"])
    battery = c1.slider("Battery capacity (kWh)", *bundle["limits"]["battery"], value=70)
    discount = c2.slider("Discount (%)", *bundle["limits"]["discount"], value=9)
    month = c3.selectbox("Month", range(1, 13), format_func=lambda m: MONTHS[m - 1])

    st.subheader("Choose models")
    m1, m2, m3 = st.columns(3)
    with m1:
        units_model = model_picker("Units model (regression)", "units")
    with m2:
        rev_model = model_picker("Revenue model (regression)", "revenue")
    with m3:
        clf_model = model_picker("Sales class model (classification)", "highlow")

    known = st.number_input("Units sold, if already known (0 = use the predicted units)", min_value=0, value=0)

    if st.button("Predict"):
        row = pd.DataFrame([{
            "Region": region, "Brand": brand, "Model": model, "Vehicle_Type": vtype,
            "Customer_Segment": segment, "Fast_Charging_Option": fast,
            "Battery_Capacity_kWh": battery, "Discount_Percentage": discount, "Month": month,
        }])
        units = float(predict_units(row, units_model)[0])
        use_units = known if known > 0 else units
        revenue = float(predict_revenue(row.assign(Units_Sold=use_units), rev_model)[0])

        highlow = models["highlow"][clf_model].predict(row[FEATURES])[0]
        perf_model = models["performance"][clf_model]
        performance = perf_model.predict(row[FEATURES])[0]
        demand = {"Poor": "Low", "Average": "Medium", "Excellent": "High"}[performance]

        st.subheader("Result")
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Expected units", f"{units:.0f}")
        r2.metric("Estimated revenue", money(revenue))
        r3.metric("Sales", highlow)
        r4.metric("Performance", performance)
        r5.metric("Demand", demand)

        probs = pd.DataFrame({"Performance": perf_model.classes_,
                              "Probability": perf_model.predict_proba(row[FEATURES])[0]})
        st.plotly_chart(px.bar(probs, x="Performance", y="Probability",
                               category_orders={"Performance": ["Poor", "Average", "Excellent"]},
                               title="Probability of each performance level"), width="stretch")
        st.caption(f"High sales means more than {cuts['median']:.0f} units. Poor is up to {cuts['q33']:.0f} units, "
                   f"Average is up to {cuts['q66']:.0f} units, Excellent is more. "
                   "Units sold are hard to predict from this data (see Model Comparison).")

# --------------------------------------------------------- Region and Vehicle
elif page == "Region and Vehicle":
    st.title("Expected Sales for a Region and Vehicle")

    c1, c2, c3, c4 = st.columns(4)
    region = c1.selectbox("Region", options["Region"])
    brand = c2.selectbox("Brand", options["Brand"])
    model = c3.selectbox("Model", options["Model"])
    vtype = c4.selectbox("Vehicle type", options["Vehicle_Type"])
    units_model = model_picker("Regression model", "units")
    rev_model = best["revenue"]

    # use the other details (segment, battery, discount, month) from past records
    test = data.copy()
    test["Region"], test["Brand"], test["Model"], test["Vehicle_Type"] = region, brand, model, vtype
    test["Units_Sold"] = predict_units(test, units_model)
    exp_units = test["Units_Sold"].mean()
    exp_revenue = predict_revenue(test, rev_model).mean()

    r1, r2, r3 = st.columns(3)
    r1.metric("Expected units per record", f"{exp_units:.0f}")
    r2.metric("Expected revenue per record", money(exp_revenue))
    r3.metric("Demand", demand_level(exp_units))

    past = data[(data["Region"] == region) & (data["Brand"] == brand)]
    st.subheader(f"Past records for {brand} in {region}")
    if past.empty:
        st.write("No past records.")
    else:
        st.write(f"{len(past)} records, average {past['Units_Sold'].mean():.0f} units and "
                 f"{money(past['Revenue'].mean())} revenue per record.")
        monthly = past.groupby("Date", as_index=False)["Units_Sold"].mean()
        st.plotly_chart(px.line(monthly, x="Date", y="Units_Sold", markers=True,
                                title="Average units per record by month"), width="stretch")

# ------------------------------------------------- Compare Brands and Regions
elif page == "Compare Brands and Regions":
    st.title("Compare Brands and Regions")

    brands = st.multiselect("Brands", options["Brand"], default=options["Brand"])
    regions = st.multiselect("Regions", options["Region"], default=options["Region"])
    measure = st.radio("Measure", ["Units_Sold", "Revenue"], horizontal=True)
    df = data[data["Brand"].isin(brands) & data["Region"].isin(regions)]

    if df.empty:
        st.write("No records for this selection.")
        st.stop()

    grouped = df.groupby(["Brand", "Region"], as_index=False)[measure].sum()
    st.plotly_chart(px.bar(grouped, x="Brand", y=measure, color="Region", barmode="group",
                           title=f"Total {measure} by brand and region"), width="stretch")
    table = grouped.pivot(index="Brand", columns="Region", values=measure).fillna(0)
    st.plotly_chart(px.imshow(table, text_auto=".2s", color_continuous_scale="Blues",
                              title="Brand and region table"), width="stretch")

# ---------------------------------------------------------- Model Comparison
else:
    st.title("Model Comparison")
    st.write("Every model was tested with 5-fold cross-validation, "
             "so the scores are on records the model had not seen.")

    st.subheader("Units sold (regression)")
    t = pd.DataFrame(scores["units"]).T.round(3)
    t["MAE"] = t["MAE"].round(1)
    st.dataframe(t)
    st.write(f"Always guessing the average gives an MAE of {bundle['baseline']['units_MAE']:.1f}.")

    st.subheader("Revenue (regression, units sold known)")
    t = pd.DataFrame(scores["revenue"]).T
    t["MAE"] = t["MAE"].apply(money)
    t["R2"] = t["R2"].round(3)
    st.dataframe(t)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("High or low sales")
        st.dataframe(pd.DataFrame(scores["highlow"]).T.round(3))
        st.write(f"Always guessing one class gives {bundle['baseline']['highlow_accuracy']:.3f}.")
    with c2:
        st.subheader("Poor, average or excellent")
        st.dataframe(pd.DataFrame(scores["performance"]).T.round(3))
        st.write(f"Always guessing one class gives {bundle['baseline']['performance_accuracy']:.3f}.")

    st.subheader("Summary")
    st.write("Revenue can be predicted well when the units sold are known. "
             "Units sold cannot be predicted from the columns in this dataset, "
             "so every model is close to guessing for that task.")
