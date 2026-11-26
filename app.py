import streamlit as st
import pandas as pd
import plotly.express as px
import os

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Secure AI Cloud Resource Optimization",
    page_icon="☁️",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>
    .main-title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #666;
        margin-bottom: 25px;
    }

    .metric-card {
        padding: 18px;
        border-radius: 12px;
        background-color: #f5f7fa;
        border: 1px solid #ddd;
        text-align: center;
    }

    .metric-title {
        font-size: 15px;
        color: #555;
    }

    .metric-value {
        font-size: 28px;
        font-weight: bold;
    }

    .section-title {
        font-size: 25px;
        font-weight: 650;
        margin-top: 25px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# LOAD DATA
# ==========================================================

SUMMARY_FILE = "results/summary.csv"
DETAIL_FILE = "results/comparison_results.csv"

if not os.path.exists(SUMMARY_FILE):
    st.error("results/summary.csv not found.")
    st.stop()

if not os.path.exists(DETAIL_FILE):
    st.error("results/comparison_results.csv not found.")
    st.stop()

summary = pd.read_csv(SUMMARY_FILE)
details = pd.read_csv(DETAIL_FILE)

traditional = summary[summary["system"] == "Traditional"].iloc[0]
dqn = summary[summary["system"] == "DQN"].iloc[0]


# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    '<div class="main-title">☁️ Secure AI Cloud Resource Optimization</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Reinforcement Learning based Cloud Resource Allocation — '
    'Traditional vs DQN'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("Dashboard")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Performance Comparison",
        "DQN Decisions",
        "Experimental Data"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    **Proposed Model:** DQN

    **Baseline:** Traditional 100% allocation

    **Actions:**  
    60%, 80%, 100%, 120%, 150%

    **Objective:**  
    Improve resource utilization while
    reducing wastage, energy and cost.
    """
)


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def improvement(dqn_value, traditional_value, lower_is_better=False):

    if traditional_value == 0:
        return 0

    value = ((dqn_value - traditional_value) /
             abs(traditional_value)) * 100

    if lower_is_better:
        value = -value

    return value


def format_change(value):

    if value > 0:
        return f"↑ {value:.1f}%"
    elif value < 0:
        return f"↓ {abs(value):.1f}%"
    else:
        return "0%"


# ==========================================================
# OVERVIEW
# ==========================================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">📊 System Overview</div>',
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # KPI ROW 1
    # ------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "CPU Utilization",
            f"{dqn['cpu_utilization']:.2f}%",
            f"{improvement(dqn['cpu_utilization'], traditional['cpu_utilization']):.1f}%"
        )

    with c2:
        st.metric(
            "Memory Utilization",
            f"{dqn['memory_utilization']:.2f}%",
            f"{improvement(dqn['memory_utilization'], traditional['memory_utilization']):.1f}%"
        )

    with c3:
        st.metric(
            "Resource Wastage",
            f"{dqn['resource_wastage']:.2f}%",
            f"{improvement(dqn['resource_wastage'], traditional['resource_wastage'], True):.1f}%"
        )

    with c4:
        st.metric(
            "Allocation Efficiency",
            f"{dqn['allocation_efficiency']:.2f}%",
            f"{improvement(dqn['allocation_efficiency'], traditional['allocation_efficiency']):.1f}%"
        )

    # ------------------------------------------------------
    # KPI ROW 2
    # ------------------------------------------------------

    st.markdown("")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Energy Consumption",
            f"{dqn['energy_consumption']:.4f}",
            f"{improvement(dqn['energy_consumption'], traditional['energy_consumption'], True):.1f}%"
        )

    with c2:
        st.metric(
            "Cloud Cost",
            f"{dqn['cost']:.4f}",
            f"{improvement(dqn['cost'], traditional['cost'], True):.1f}%"
        )

    with c3:
        st.metric(
            "Security Risk",
            f"{dqn['security_risk']:.2f}%",
            f"{improvement(dqn['security_risk'], traditional['security_risk'], True):.1f}%"
        )

    with c4:
        st.metric(
            "SLA Violations",
            int(dqn["sla_violation"]),
            f"{int(dqn['sla_violation'] - traditional['sla_violation'])} vs baseline"
        )

    # ------------------------------------------------------
    # SUMMARY TABLE
    # ------------------------------------------------------

    st.markdown(
        '<div class="section-title">Traditional vs DQN</div>',
        unsafe_allow_html=True
    )

    comparison = pd.DataFrame({
        "Metric": [
            "CPU Utilization",
            "Memory Utilization",
            "Resource Wastage",
            "SLA Violations",
            "Energy Consumption",
            "Cost",
            "Security Risk",
            "Allocation Efficiency"
        ],
        "Traditional": [
            traditional["cpu_utilization"],
            traditional["memory_utilization"],
            traditional["resource_wastage"],
            traditional["sla_violation"],
            traditional["energy_consumption"],
            traditional["cost"],
            traditional["security_risk"],
            traditional["allocation_efficiency"]
        ],
        "DQN": [
            dqn["cpu_utilization"],
            dqn["memory_utilization"],
            dqn["resource_wastage"],
            dqn["sla_violation"],
            dqn["energy_consumption"],
            dqn["cost"],
            dqn["security_risk"],
            dqn["allocation_efficiency"]
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# PERFORMANCE COMPARISON
# ==========================================================

elif page == "Performance Comparison":

    st.markdown(
        '<div class="section-title">📈 Performance Comparison</div>',
        unsafe_allow_html=True
    )

    metrics = [
        ("CPU Utilization", "cpu_utilization"),
        ("Memory Utilization", "memory_utilization"),
        ("Resource Wastage", "resource_wastage"),
        ("SLA Violations", "sla_violation"),
        ("Energy Consumption", "energy_consumption"),
        ("Cloud Cost", "cost"),
        ("Security Risk", "security_risk"),
        ("Allocation Efficiency", "allocation_efficiency")
    ]

    for title, column in metrics:

        chart_data = pd.DataFrame({
            "System": ["Traditional", "DQN"],
            "Value": [
                traditional[column],
                dqn[column]
            ]
        })

        fig = px.bar(
            chart_data,
            x="System",
            y="Value",
            text="Value",
            title=title,
            barmode="group"
        )

        fig.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside"
        )

        fig.update_layout(
            height=400,
            margin=dict(l=30, r=30, t=60, b=30)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ==========================================================
# DQN DECISIONS
# ==========================================================

elif page == "DQN Decisions":

    st.markdown(
        '<div class="section-title">🤖 DQN Resource Allocation Decisions</div>',
        unsafe_allow_html=True
    )

    if "action" not in details.columns:

        st.warning(
            "Action information is not available in comparison_results.csv."
        )

    else:

        dqn_data = details[
            details["system"] == "DQN"
        ].copy()

        action_counts = (
            dqn_data["action"]
            .value_counts()
            .sort_index()
        )

        action_labels = {
            0: "60%",
            1: "80%",
            2: "100%",
            3: "120%",
            4: "150%"
        }

        action_df = pd.DataFrame({
            "Action": [
                action_labels.get(i, str(i))
                for i in action_counts.index
            ],
            "Number of Decisions": action_counts.values
        })

        fig = px.bar(
            action_df,
            x="Action",
            y="Number of Decisions",
            text="Number of Decisions",
            title="DQN Allocation Strategy"
        )

        fig.update_traces(
            textposition="outside"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("### Allocation Strategy")

        st.write(
            """
            The DQN agent dynamically selects how much CPU and memory
            should be allocated to each workload.

            **Available actions:**

            - 60% — aggressive resource saving
            - 80% — moderate resource saving
            - 100% — standard allocation
            - 120% — additional resources
            - 150% — high resource allocation
            """
        )

        # --------------------------------------------------
        # ACTION TABLE
        # --------------------------------------------------

        action_display = action_df.copy()

        action_display["Percentage"] = (
            action_display["Number of Decisions"] /
            action_display["Number of Decisions"].sum()
        ) * 100

        action_display["Percentage"] = (
            action_display["Percentage"].round(2)
        )

        st.dataframe(
            action_display,
            use_container_width=True,
            hide_index=True
        )


# ==========================================================
# EXPERIMENTAL DATA
# ==========================================================

elif page == "Experimental Data":

    st.markdown(
        '<div class="section-title">🔬 Experimental Results</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Total experimental records: **{len(details):,}**"
    )

    # ------------------------------------------------------
    # FILTER
    # ------------------------------------------------------

    selected_system = st.selectbox(
        "Select System",
        ["All", "Traditional", "DQN"]
    )

    if selected_system != "All":

        filtered_data = details[
            details["system"] == selected_system
        ]

    else:

        filtered_data = details

    st.dataframe(
        filtered_data,
        use_container_width=True,
        height=500
    )

    # ------------------------------------------------------
    # DOWNLOAD
    # ------------------------------------------------------

    csv_data = filtered_data.to_csv(index=False)

    st.download_button(
        label="⬇️ Download Experimental Data",
        data=csv_data,
        file_name="cloud_optimization_results.csv",
        mime="text/csv"
    )

    # ------------------------------------------------------
    # SUMMARY DOWNLOAD
    # ------------------------------------------------------

    summary_csv = summary.to_csv(index=False)

    st.download_button(
        label="⬇️ Download Summary",
        data=summary_csv,
        file_name="cloud_optimization_summary.csv",
        mime="text/csv"
    )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.caption(
    "Secure AI Cloud Resource Optimization using Reinforcement Learning | "
    "Traditional Baseline vs DQN"
)