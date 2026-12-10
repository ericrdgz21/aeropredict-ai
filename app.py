
from pathlib import Path
from io import BytesIO

import streamlit as st
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score


# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------

st.set_page_config(
    page_title="AeroPredict | Aircraft Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = Path(__file__).resolve().parent / "data.csv"

FEATURES = [
    "cycle",
    "operating_setting_1",
    "operating_setting_2",
    "temperature",
    "pressure",
    "fan_speed",
    "core_speed"
]

TARGET = "remaining_useful_life"

REQUIRED_COLUMNS = [
    "engine_id",
    "cycle",
    "operating_setting_1",
    "operating_setting_2",
    "temperature",
    "pressure",
    "fan_speed",
    "core_speed",
    "remaining_useful_life"
]


# --------------------------------------------------
# PROFESSIONAL RED / BLACK / YELLOW THEME
# --------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #090b0f;
        color: #f4f4f4;
    }

    [data-testid="stSidebar"] {
        background: #11151c;
        border-right: 1px solid #292e38;
    }

    [data-testid="stSidebar"] * {
        color: #eeeeee;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    h1, h2, h3 {
        font-family: 'Barlow Condensed', sans-serif !important;
        letter-spacing: 1px;
    }

    h1 {
        color: #ffffff;
        font-size: 3.3rem !important;
        font-weight: 800 !important;
    }

    h2 {
        color: #f5c400;
        font-size: 2rem !important;
    }

    h3 {
        color: #ffffff;
        font-size: 1.4rem !important;
    }

    p, label, li {
        color: #c8cbd1;
    }

    .hero {
        background: linear-gradient(110deg, #171b23 0%, #260d12 65%, #101318 100%);
        border: 1px solid #4b2229;
        border-left: 6px solid #d71920;
        border-radius: 15px;
        padding: 30px 34px;
        margin-bottom: 25px;
    }

    .hero-kicker {
        color: #f5c400;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 3px;
        text-transform: uppercase;
    }

    .hero-title {
        color: white;
        font-family: 'Barlow Condensed', sans-serif;
        font-size: 3.4rem;
        font-weight: 800;
        line-height: 1.05;
        margin: 8px 0;
    }

    .hero-subtitle {
        color: #c8cbd1;
        font-size: 1rem;
        max-width: 750px;
    }

    .section-label {
        color: #f5c400;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .panel {
        background: #141922;
        border: 1px solid #2a303b;
        border-radius: 13px;
        padding: 20px;
        margin-bottom: 15px;
    }

    .metric-card {
        background: #141922;
        border: 1px solid #303744;
        border-top: 3px solid #d71920;
        border-radius: 12px;
        padding: 18px;
        min-height: 115px;
    }

    .metric-label {
        color: #9ca3af;
        font-size: 0.76rem;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .metric-value {
        color: #f5c400;
        font-family: 'Barlow Condensed', sans-serif;
        font-size: 2.3rem;
        font-weight: 700;
        margin-top: 5px;
    }

    .metric-note {
        color: #aeb4bf;
        font-size: 0.75rem;
    }

    .status-tag {
        display: inline-block;
        background: #29220b;
        border: 1px solid #8c7111;
        border-radius: 30px;
        color: #f5c400;
        padding: 5px 12px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .red-tag {
        display: inline-block;
        background: #321419;
        border: 1px solid #8b2934;
        border-radius: 30px;
        color: #ff7b83;
        padding: 5px 12px;
        font-size: 0.72rem;
        font-weight: 700;
    }

    .diagram-box {
        background: #111720;
        border: 1px solid #303744;
        border-radius: 13px;
        padding: 18px;
        margin: 12px 0 22px 0;
    }

    .flow-step {
        background: #1a202b;
        border: 1px solid #555e6d;
        border-radius: 10px;
        padding: 15px 8px;
        text-align: center;
        color: #f4f4f4;
        font-size: 0.82rem;
        font-weight: 700;
        min-height: 75px;
    }

    .flow-step-red {
        border: 1px solid #d71920;
        background: #291419;
    }

    .flow-step-yellow {
        border: 1px solid #a98a14;
        background: #29230e;
    }

    .flow-arrow {
        color: #f5c400;
        font-size: 1.5rem;
        text-align: center;
        padding-top: 15px;
    }

    .small-muted {
        color: #9299a5;
        font-size: 0.78rem;
    }

    .stButton > button {
        background: #d71920;
        color: white;
        border: 1px solid #ef3c44;
        border-radius: 8px;
        font-weight: 700;
        padding: 0.65rem 1.1rem;
    }

    .stButton > button:hover {
        background: #a80f16;
        color: white;
        border-color: #f5c400;
    }

    div[data-testid="stFormSubmitButton"] button {
        background: #d71920;
        color: white;
        border: 1px solid #ef3c44;
        font-weight: 700;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: #a80f16;
        color: white;
    }

    [data-testid="stMetric"] {
        background: #141922;
        border: 1px solid #303744;
        border-radius: 10px;
        padding: 13px;
    }

    [data-testid="stMetricValue"] {
        color: #f5c400;
    }

    [data-testid="stMetricLabel"] {
        color: #aeb4bf;
    }

    .stTabs [data-baseweb="tab"] {
        color: #c8cbd1;
    }

    .stTabs [aria-selected="true"] {
        color: #f5c400 !important;
        border-bottom-color: #d71920 !important;
    }

    hr {
        border-color: #303744;
    }

    .footer {
        border-top: 1px solid #303744;
        padding-top: 18px;
        margin-top: 35px;
        color: #858c98;
        font-size: 0.75rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

def load_and_validate_data(csv_bytes):
    data = pd.read_csv(BytesIO(csv_bytes))

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Your CSV is missing these columns: "
            + ", ".join(missing_columns)
        )

    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError(
            "Your dataset contains blank values. "
            "Check data.csv and fill in or correct those values."
        )

    data["engine_id"] = data["engine_id"].astype(str).str.strip()

    if (data["engine_id"] == "").any():
        raise ValueError("Some engine IDs are blank.")

    for column in FEATURES + [TARGET]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    if data[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError(
            "Some sensor or target values are not valid numbers."
        )

    if not data[FEATURES + [TARGET]].apply(
        lambda column: column.map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        ).all()
    ).all():
        raise ValueError(
            "Your dataset contains invalid or infinite numeric values."
        )

    if (data["cycle"] <= 0).any():
        raise ValueError("Cycle values must be greater than zero.")

    if not (data["cycle"] % 1 == 0).all():
        raise ValueError("Cycle values must be whole numbers.")

    if (data[TARGET] < 0).any():
        raise ValueError(
            "Remaining useful life cannot be negative."
        )

    if data.duplicated(subset=["engine_id", "cycle"]).any():
        raise ValueError(
            "Duplicate engine ID and cycle combinations were found."
        )

    if data["engine_id"].nunique() < 3:
        raise ValueError(
            "The dataset needs at least three different engine IDs "
            "for this demonstration."
        )

    if len(data) < 10:
        raise ValueError(
            "The dataset needs at least 10 rows."
        )

    return data


# --------------------------------------------------
# TRAIN AND EVALUATE THE MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner="Training AeroPredict model...")
def train_model(csv_bytes):
    data = load_and_validate_data(csv_bytes)

    X = data[FEATURES]
    y = data[TARGET]
    groups = data["engine_id"]

    # Keep entire engines separate between training and testing.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=1,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2
    )

    model.fit(X_train, y_train)

    # Evaluate only on the held-out engine.
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    baseline_prediction = [y_train.mean()] * len(y_test)
    baseline_mae = mean_absolute_error(
        y_test,
        baseline_prediction
    )

    importance = pd.DataFrame({
        "Sensor / Input": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    test_results = pd.DataFrame({
        "Actual RUL": y_test.values,
        "Predicted RUL": predictions
    })

    return (
        model,
        data,
        mae,
        r2,
        baseline_mae,
        importance,
        test_results,
        len(X_train),
        len(X_test)
    )


# --------------------------------------------------
# LOAD DATA AND TRAIN MODEL
# --------------------------------------------------

if not DATA_PATH.exists():
    st.error(
        "Could not find data.csv. Place data.csv in the same "
        "folder as app.py."
    )
    st.stop()

try:
    csv_bytes = DATA_PATH.read_bytes()

    (
        model,
        data,
        mae,
        r2,
        baseline_mae,
        importance,
        test_results,
        training_rows,
        testing_rows
    ) = train_model(csv_bytes)

except Exception as error:
    st.error(f"Unable to load or train the model: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style="padding: 8px 0 18px 0;">
        <div style="color:#f5c400;font-size:0.72rem;
                    letter-spacing:3px;font-weight:700;">
            AEROSPACE INTELLIGENCE
        </div>
        <div style="font-family:'Barlow Condensed';
                    font-size:2.1rem;font-weight:800;color:white;">
            AEROPREDICT
        </div>
        <div style="color:#9299a5;font-size:0.78rem;">
            Aircraft Engine Monitoring Prototype
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### SYSTEM STATUS")
    st.markdown(
        '<span class="status-tag">MODEL TRAINED</span>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("### DATASET")
    st.write(f"**Records:** {len(data)}")
    st.write(f"**Engine profiles:** {data['engine_id'].nunique()}")
    st.write(f"**Sensor inputs:** {len(FEATURES)}")

    st.markdown("---")

    st.markdown("### NAVIGATION")
    page = st.radio(
        "Select a section",
        [
            "Dashboard",
            "RUL Predictor",
            "Sensor Analysis",
            "Model Performance",
            "About AeroPredict"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.caption("EDUCATIONAL PROTOTYPE • NOT FOR FLIGHT USE")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-kicker">
        AEROSPACE ENGINEERING • MACHINE LEARNING
    </div>
    <div class="hero-title">
        AEROPREDICT
    </div>
    <div class="hero-subtitle">
        Predictive engine monitoring through sensor data and
        machine learning. Explore engine trends, estimate remaining
        useful life, and understand the model's results.
    </div>
    <br>
    <span class="status-tag">SYSTEM ONLINE</span>
    &nbsp;
    <span class="red-tag">SYNTHETIC DATA DEMO</span>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "Dashboard":

    st.markdown('<div class="section-label">01 / OVERVIEW</div>',
                unsafe_allow_html=True)
    st.header("Aircraft Engine Intelligence")

    st.write(
        "AeroPredict analyzes engine sensor measurements and "
        "estimates remaining useful life (RUL) in operating cycles."
    )

    # Dashboard metric cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Dataset records</div>
            <div class="metric-value">{len(data)}</div>
            <div class="metric-note">Synthetic observations</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Engine profiles</div>
            <div class="metric-value">{data['engine_id'].nunique()}</div>
            <div class="metric-note">Fictional engine IDs</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model MAE</div>
            <div class="metric-value">{mae:.2f}</div>
            <div class="metric-note">Cycles on held-out data</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Input variables</div>
            <div class="metric-value">{len(FEATURES)}</div>
            <div class="metric-note">Numeric model features</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("---")

    # Aircraft image section
    st.markdown('<div class="section-label">02 / NASA AIRCRAFT</div>',
                unsafe_allow_html=True)
    st.header("NASA Research Aircraft")

    st.write(
        "These real NASA aircraft provide aerospace context and "
        "visual inspiration for the project. They are not connected "
        "to AeroPredict's synthetic engine dataset."
    )

    image1, image2 = st.columns(2)

    with image1:
        st.image(
            "https://www.nasa.gov/wp-content/uploads/2026/04/"
            "x-59-flight-9-screen-grab.jpg",
            use_container_width=True
        )
        st.markdown("**NASA X-59 Quiet Supersonic Research Aircraft**")
        st.caption(
            "NASA photograph, April 14, 2026. "
            "Image credit: NASA."
        )
        st.markdown(
            "[View NASA X-59 image source]"
            "(https://www.nasa.gov/image-detail/x-59-flight-9-screen-grab/)"
        )

    with image2:
        st.image(
            "https://www.nasa.gov/wp-content/uploads/2023/03/"
            "jsc2015e102917_alt.jpg",
            use_container_width=True
        )
        st.markdown("**NASA WB-57 Research Aircraft**")
        st.caption(
            "NASA WB-57 aircraft flying over Houston. "
            "Image credit: NASA."
        )
        st.markdown(
            "[View NASA WB-57 image source]"
            "(https://www.nasa.gov/image-detail/nasas-wb-57-aircraft/)"
        )

    st.markdown("---")

    # Data flow diagram
    st.markdown('<div class="section-label">03 / SYSTEM WORKFLOW</div>',
                unsafe_allow_html=True)
    st.header("How AeroPredict Works")

    st.markdown("""
    <div class="diagram-box">
        <div style="text-align:center;color:#f5c400;
                    font-weight:700;letter-spacing:2px;
                    margin-bottom:16px;">
            SENSOR DATA → MACHINE LEARNING → PREDICTION
        </div>
        <div style="display:grid;
                    grid-template-columns:1fr 35px 1fr 35px 1fr;
                    align-items:center;gap:5px;">
            <div class="flow-step">
                <div style="font-size:1.5rem;">✈</div>
                AIRCRAFT ENGINE
                <div class="small-muted">Operating cycles</div>
            </div>
            <div class="flow-arrow">→</div>
            <div class="flow-step flow-step-red">
                <div style="font-size:1.5rem;">⌁</div>
                SENSOR INPUTS
                <div class="small-muted">Temperature • Pressure • Speed</div>
            </div>
            <div class="flow-arrow">→</div>
            <div class="flow-step flow-step-yellow">
                <div style="font-size:1.5rem;">AI</div>
                RANDOM FOREST
                <div class="small-muted">Machine learning model</div>
            </div>
        </div>
        <div style="text-align:center;color:#f5c400;
                    font-size:1.4rem;margin:8px;">↓</div>
        <div style="max-width:330px;margin:auto;"
             class="flow-step flow-step-yellow">
            <div style="font-size:1.4rem;">◷</div>
            ESTIMATED REMAINING USEFUL LIFE
            <div class="small-muted">Predicted operating cycles</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "This workflow is a simplified educational example. "
        "The current model uses synthetic data, not live aircraft sensors."
    )


# --------------------------------------------------
# RUL PREDICTOR PAGE
# --------------------------------------------------

elif page == "RUL Predictor":

    st.markdown('<div class="section-label">02 / PREDICTION CENTER</div>',
                unsafe_allow_html=True)
    st.header("Engine Remaining Useful Life")
    st.write(
        "Enter example sensor measurements to estimate remaining "
        "useful life using the trained Random Forest model."
    )

    st.markdown("""
    <div class="panel">
        <b style="color:#f5c400;">INPUT GUIDANCE</b><br>
        Adjust the values below. The available ranges are based on
        the existing synthetic dataset.
    </div>
    """, unsafe_allow_html=True)

    # The selected engine is for displaying its example data only.
    selected_engine = st.selectbox(
        "Choose an example engine profile",
        sorted(data["engine_id"].unique())
    )

    engine_data = data[data["engine_id"] == selected_engine]

    st.caption(
        "The engine ID is used to select an example profile. "
        "It is not used as a model feature."
    )

    # Start with the selected engine's median sensor values.
    defaults = engine_data[FEATURES].median()

    with st.form("prediction_form"):

        st.subheader("Operating Conditions")
        c1, c2 = st.columns(2)

        with c1:
            cycle = st.number_input(
                "Operating cycle",
                min_value=float(data["cycle"].min()),
                max_value=float(data["cycle"].max()),
                value=float(defaults["cycle"]),
                step=1.0
            )

            setting_1 = st.number_input(
                "Operating setting 1",
                min_value=float(data["operating_setting_1"].min()),
                max_value=float(data["operating_setting_1"].max()),
                value=float(defaults["operating_setting_1"]),
                format="%.4f"
            )

            setting_2 = st.number_input(
                "Operating setting 2",
                min_value=float(data["operating_setting_2"].min()),
                max_value=float(data["operating_setting_2"].max()),
                value=float(defaults["operating_setting_2"]),
                format="%.4f"
            )

        with c2:
            temperature = st.number_input(
                "Temperature",
                min_value=float(data["temperature"].min()),
                max_value=float(data["temperature"].max()),
                value=float(defaults["temperature"]),
                format="%.3f"
            )

            pressure = st.number_input(
                "Pressure",
                min_value=float(data["pressure"].min()),
                max_value=float(data["pressure"].max()),
                value=float(defaults["pressure"]),
                format="%.3f"
            )

            fan_speed = st.number_input(
                "Fan speed",
                min_value=float(data["fan_speed"].min()),
                max_value=float(data["fan_speed"].max()),
                value=float(defaults["fan_speed"]),
                format="%.3f"
            )

            core_speed = st.number_input(
                "Core speed",
                min_value=float(data["core_speed"].min()),
                max_value=float(data["core_speed"].max()),
                value=float(defaults["core_speed"]),
                format="%.3f"
            )

        submitted = st.form_submit_button(
            "RUN AEROPREDICT ANALYSIS",
            use_container_width=True
        )

    if submitted:

        user_input = pd.DataFrame([{
            "cycle": int(cycle),
            "operating_setting_1": setting_1,
            "operating_setting_2": setting_2,
            "temperature": temperature,
            "pressure": pressure,
            "fan_speed": fan_speed,
            "core_speed": core_speed
        }])

        prediction = model.predict(user_input[FEATURES])[0]
        prediction = max(0, prediction)

        st.markdown("---")
        st.markdown(
            '<div class="section-label">MODEL OUTPUT</div>',
            unsafe_allow_html=True
        )

        result_col1, result_col2 = st.columns([1, 2])

        with result_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">
                    Estimated remaining useful life
                </div>
                <div class="metric-value">
                    {prediction:.1f}
                </div>
                <div class="metric-note">
                    Estimated operating cycles
                </div>
            </div>
            """, unsafe_allow_html=True)

        with result_col2:
            st.subheader("Prediction explanation")
            st.write(
                "The Random Forest model compared the entered sensor "
                "measurements with patterns it learned from the "
                "training dataset."
            )
            st.write(
                f"**Estimated RUL:** {prediction:.1f} cycles"
            )
            st.caption(
                "This is a model estimate from a small synthetic "
                "dataset, not an actual maintenance recommendation."
            )


# --------------------------------------------------
# SENSOR ANALYSIS PAGE
# --------------------------------------------------

elif page == "Sensor Analysis":

    st.markdown('<div class="section-label">03 / SENSOR INTELLIGENCE</div>',
                unsafe_allow_html=True)
    st.header("Engine Sensor Analysis")

    selected_engine = st.selectbox(
        "Select engine profile",
        sorted(data["engine_id"].unique()),
        key="sensor_engine"
    )

    engine_data = data[
        data["engine_id"] == selected_engine
    ].sort_values("cycle")

    sensor_choice = st.selectbox(
        "Choose a sensor measurement",
        [
            "temperature",
            "pressure",
            "fan_speed",
            "core_speed",
            "operating_setting_1",
            "operating_setting_2",
            "remaining_useful_life"
        ]
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader(f"{sensor_choice.replace('_', ' ').title()} Trend")

    chart_data = engine_data.set_index("cycle")[[sensor_choice]]
    st.line_chart(chart_data)

    st.caption(
        "This chart displays the selected engine's synthetic "
        "measurements across its recorded cycles."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Engine Data Table")
    st.dataframe(
        engine_data,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# MODEL PERFORMANCE PAGE
# --------------------------------------------------

elif page == "Model Performance":

    st.markdown('<div class="section-label">04 / MODEL VALIDATION</div>',
                unsafe_allow_html=True)
    st.header("Machine Learning Performance")

    st.write(
        "The model was evaluated on an entire engine that was "
        "held out from training. This helps test whether the model "
        "can work with a separate engine profile."
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Mean Absolute Error",
            f"{mae:.2f} cycles"
        )

    with metric2:
        st.metric(
            "R² Score",
            f"{r2:.3f}"
        )

    with metric3:
        st.metric(
            "Baseline MAE",
            f"{baseline_mae:.2f} cycles"
        )

    st.caption(
        "MAE is the average absolute prediction error. "
        "R² describes how well predictions explain variation; "
        "it can be negative on a small test set."
    )

    st.markdown("---")

    st.subheader("Training and Testing Split")

    split1, split2 = st.columns(2)

    with split1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Training records</div>
            <div class="metric-value">{training_rows}</div>
            <div class="metric-note">Used to fit the model</div>
        </div>
        """, unsafe_allow_html=True)

    with split2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Held-out test records</div>
            <div class="metric-value">{testing_rows}</div>
            <div class="metric-note">Not used during training</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("Feature Importance")

    st.write(
        "This chart shows which input variables the Random Forest "
        "used most when making predictions. Feature importance "
        "does not prove that a sensor causes engine degradation."
    )

    importance_chart = importance.set_index(
        "Sensor / Input"
    )

    st.bar_chart(importance_chart)

    st.markdown("---")

    st.subheader("Held-Out Predictions")

    st.write(
        "Actual and predicted RUL values for the held-out test engine."
    )

    st.dataframe(
        test_results.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download held-out results",
        data=test_results.to_csv(index=False),
        file_name="aeropredict_test_results.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif page == "About AeroPredict":

    st.markdown('<div class="section-label">05 / PROJECT INFORMATION</div>',
                unsafe_allow_html=True)
    st.header("About AeroPredict")

    st.write(
        "AeroPredict is a beginner-level aerospace AI prototype "
        "designed to explore how machine learning can estimate "
        "aircraft engine remaining useful life."
    )

    st.markdown("""
    <div class="panel">
        <h3 style="color:#f5c400;">PROJECT PURPOSE</h3>
        AeroPredict demonstrates how sensor measurements can be
        analyzed to identify patterns and estimate remaining
        useful life in operating cycles.
    </div>

    <div class="panel">
        <h3 style="color:#f5c400;">MACHINE LEARNING TASK</h3>
        Regression — the model predicts a numerical value:
        remaining useful life.
    </div>

    <div class="panel">
        <h3 style="color:#f5c400;">MODEL</h3>
        Random Forest Regressor using scikit-learn.
    </div>

    <div class="panel">
        <h3 style="color:#f5c400;">DATA</h3>
        A small, fictional dataset containing six example engine
        profiles and synthetic sensor measurements.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Conceptual Engine Sensor Diagram")

    st.markdown("""
    <div class="diagram-box">
        <svg viewBox="0 0 760 260" width="100%"
             xmlns="http://www.w3.org/2000/svg">
            <rect x="8" y="8" width="744" height="244"
                  rx="14" fill="#111720" stroke="#303744"/>

            <text x="380" y="34" text-anchor="middle"
                  fill="#f5c400" font-size="15"
                  font-weight="bold">
                SIMPLIFIED ENGINE MONITORING CONCEPT
            </text>

            <rect x="35" y="75" width="135" height="105"
                  rx="12" fill="#291419" stroke="#d71920"
                  stroke-width="2"/>
            <text x="102" y="111" text-anchor="middle"
                  fill="white" font-size="14" font-weight="bold">
                TEMPERATURE
            </text>
            <text x="102" y="137" text-anchor="middle"
                  fill="#f5c400" font-size="12">
                Sensor
            </text>

            <rect x="205" y="75" width="135" height="105"
                  rx="12" fill="#1a202b" stroke="#687386"
                  stroke-width="2"/>
            <text x="272" y="111" text-anchor="middle"
                  fill="white" font-size="14" font-weight="bold">
                PRESSURE
            </text>
            <text x="272" y="137" text-anchor="middle"
                  fill="#f5c400" font-size="12">
                Sensor
            </text>

            <rect x="375" y="75" width="135" height="105"
                  rx="12" fill="#1a202b" stroke="#687386"
                  stroke-width="2"/>
            <text x="442" y="111" text-anchor="middle"
                  fill="white" font-size="14" font-weight="bold">
                FAN / CORE
            </text>
            <text x="442" y="137" text-anchor="middle"
                  fill="#f5c400" font-size="12">
                Speed
            </text>

            <rect x="555" y="75" width="165" height="105"
                  rx="12" fill="#29230e" stroke="#f5c400"
                  stroke-width="2"/>
            <text x="637" y="111" text-anchor="middle"
                  fill="white" font-size="14" font-weight="bold">
                AI MODEL
            </text>
            <text x="637" y="137" text-anchor="middle"
                  fill="#f5c400" font-size="12">
                RUL estimate
            </text>

            <path d="M170 127 L195 127 M340 127 L365 127
                     M510 127 L545 127"
                  stroke="#f5c400" stroke-width="3"
                  fill="none"/>
            <path d="M188 120 L196 127 L188 134
                     M358 120 L366 127 L358 134
                     M538 120 L546 127 L538 134"
                  stroke="#f5c400" stroke-width="2"
                  fill="none"/>

            <text x="380" y="220" text-anchor="middle"
                  fill="#9299a5" font-size="12">
                Conceptual illustration only — not an aircraft engine blueprint
            </text>
        </svg>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Important Limitations")

    st.warning(
        "AeroPredict is an educational prototype. Its dataset is "
        "synthetic, small, and not validated for real aircraft engines. "
        "It must not be used to make actual aircraft inspection, "
        "maintenance, or flight-safety decisions."
    )

    st.write(
        "NASA aircraft photographs shown in this app are reference "
        "images only. NASA did not create, approve, or validate "
        "this AeroPredict prototype."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    AEROPREDICT • AIRCRAFT ENGINE INTELLIGENCE<br>
    EDUCATIONAL AI PROTOTYPE • NOT FOR REAL-WORLD MAINTENANCE USE
</div>
""", unsafe_allow_html=True)

