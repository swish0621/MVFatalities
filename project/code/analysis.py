# This file conducts analysis on the cleaned DataFrame created from the Motor_Vehicle_Collisions_-_Crashes dataset
# Conducts correlation analysis, risk analysis, temporal analysis, and regression classification

from project.code.load import *
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def run_analysis():
    #--------------------
    # Correlation Analysis
    #--------------------

    # Pearson correlation analysis is used to rank features by association to the target FATAL 
    corr_with_fatalities = df.corr(numeric_only=True)["FATAL"].sort_values(ascending=False)

    # Drop catch all categories and the target to keep results interpretable 
    corr_with_fatalities = corr_with_fatalities.drop(labels=corr_with_fatalities.index[corr_with_fatalities.index.str.contains("UNKNOWN|FATAL|OTHER")])

    # Limit results to only show the most significant associations 
    corr_with_fatalities = corr_with_fatalities.head(10)

    # Create visualization for highest correlated factors bar chart
    plt.figure(figsize=(10,5))
    corr_with_fatalities.plot(kind="barh")
    plt.title("Top 10 Factors Correlated with Fatalities")
    plt.xlabel("Correlated with FATAL")
    plt.ylabel("Factor")
    plt.tight_layout()
    plt.show()



    #--------------
    # Risk Analysis
    #-------------- 

    # Calculates relative risk 
    # Compares fatality rate with the factor vs fatality rate without the factor
    def risk_analysis(column):
        with_factor = df.loc[df[column] == 1, "FATAL"].mean()
        without_factor = df.loc[df[column] == 0, "FATAL"].mean()

        # Calculate risk if the without factor is greater than 0
        risk = with_factor / without_factor if without_factor > 0 else np.nan

        return with_factor, without_factor, risk

    # Take risk analysis of most highly correlated factors to fatalities
    rows = []
    for factor in corr_with_fatalities.index:
        with_factor, without_factor, risk = risk_analysis(factor)
        rows.append({
            "factor": factor,
            "rate_with_factor": with_factor,
            "rate_without_factor": without_factor,
            "risk": risk
        })

    # Construct a table from the Risk Factors 
    risk_table = pd.DataFrame(rows).sort_values("risk", ascending=False)
    risk_table["risk"] = risk_table["risk"].replace([np.inf, -np.inf], np.nan)
    risk_table = risk_table.dropna(subset=["risk"])

    # Visualization for risk
    plt.figure(figsize=(10,5))
    plot = risk_table.sort_values("risk")
    plt.barh(plot["factor"], plot["risk"])
    plt.title("Increased Risk of Fatality by Factor")
    plt.xlabel("Risk Factor")
    plt.ylabel("Factor")
    plt.tight_layout()
    plt.show()



    #------------------------------------------------------------
    # Fatal Crashes Involving Highest Correlated Factor Over Time 
    #------------------------------------------------------------

    # Aggregating by year and month displays trends over large periods of time 
    # The highest correlated factor was chosen for further analysis 
    factor = "VT1_MOTORCYCLE"
    monthly_count = df[(df["FATAL"] == 1) & (df[factor] == 1)].groupby(["YEAR", "MONTH"]).size()
    monthly_total = df.groupby(["YEAR", "MONTH"]).size()

    # Treat missing months as 0 Fatalities 
    monthly_count = monthly_count.reindex(monthly_total.index, fill_value=0)

    # Rate per 1000 controls for changes in total crash volume 
    rate_per_1k = (monthly_count / monthly_total) * 1000

    # Plot the time series of rate per 1k over time 
    plt.figure(figsize=(10,5))
    rate_per_1k.plot()
    plt.title("Fatal Motorcycle Crashes per 1000 Crashes Over Time")
    plt.tight_layout()
    plt.show()



    #----------------------------------------
    # View Highest Correlated Factor by Month 
    #----------------------------------------

    # Aggregating by month shows seasonal trends in crash fatalities 
    monthly_count = df[(df["FATAL"] == 1) & (df[factor] == 1)].groupby("MONTH").size()
    monthly_total = df.groupby(["MONTH"]).size()

    # Rate per 1000 controls for changes in total crash volume 
    rate_per_1k = (monthly_count / monthly_total) * 1000

    # Plot the rate per 1k by month 
    plt.figure(figsize=(10,5))
    rate_per_1k.plot(kind="bar")
    plt.title("Fatal Motorcycle Crashes per 1000 Crashes By Month")
    plt.xlabel("MONTH")
    plt.ylabel("RATE PER 1000")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()




    #--------------------------------------------
    # Risk Analysis For Only Contributing Factors 
    #--------------------------------------------

    # Drilled down version of the risk analysis to only include contributing factors 
    cf1 = [factor for factor in df.columns if factor.startswith("CF1_")]
    corr_cf1 = (df[cf1 + ["FATAL"]].corr(numeric_only=True)["FATAL"].sort_values(ascending=False))
    corr_cf1 = corr_cf1.drop(labels=corr_cf1.index[corr_cf1.index.str.contains("UNKNOWN|FATAL|OTHER")])

    rows = []
    for factor in corr_cf1.index:
        with_factor, without_factor, risk = risk_analysis(factor)
        rows.append({
            "factor": factor,
            "rate_with_factor": with_factor,
            "rate_without_factor": without_factor,
            "risk": risk
        })
    risk_table = pd.DataFrame(rows).sort_values("risk", ascending=False)
    risk_table["risk"] = risk_table["risk"].replace([np.inf, -np.inf], np.nan)
    risk_table = risk_table.dropna(subset=["risk"])

    # Visualization for risk
    plt.figure(figsize=(10,5))
    plot = risk_table.sort_values("risk")
    plt.barh(plot["factor"], plot["risk"])
    plt.title("Increased Risk of Fatality by Contributing Factor")
    plt.xlabel("Risk Factor")
    plt.ylabel("Factor")
    plt.tight_layout()
    plt.show()



    #-------------------------------------------------------------------------
    # Fatal Crashes Involving Highest Correlated Contributing Factor Over Time 
    #-------------------------------------------------------------------------

    # Aggregating by year and month displays displays trends over large periods of time 
    # The highest correlated contributing factor was chosen for further analysis
    factor = "CF1_UNSAFE SPEED"
    monthly_count = df[(df["FATAL"] == 1) & (df[factor] == 1)].groupby(["YEAR","MONTH"]).size()
    monthly_total = df.groupby(["YEAR", "MONTH"]).size()

    # Treat missing months as 0 Fatalities 
    monthly_count = monthly_count.reindex(monthly_total.index, fill_value=0)

    # Rate per 1000 controls for changes in total crash volume 
    rate_per_1k = (monthly_count / monthly_total) * 1000

    # Plot the time series of rate per 1k over time 
    plt.figure(figsize=(10,5))
    rate_per_1k.plot()
    plt.title("Fatal Unsafe Speed Crashes per 1000 Crashes Over Time")
    plt.tight_layout()
    plt.show()



    #-----------------------------------------------------
    # View Highest Correlated Contributing Factor by Month 
    #-----------------------------------------------------

    # Aggregating by month shows seasonal trends in crash fatalities 
    monthly_count = df[(df["FATAL"] == 1) & (df[factor] == 1)].groupby("MONTH").size()
    monthly_total = df.groupby(["MONTH"]).size()

    # Rate per 1000 controls for changes in total crash volume 
    rate_per_1k = (monthly_count / monthly_total) * 1000

    # Plot the rate per 1k by month 
    plt.figure(figsize=(10,5))
    rate_per_1k.plot(kind="bar")
    plt.title("Fatal Unsafe Speed Related Crashes per 1000 Crashes By Month")
    plt.xlabel("MONTH")
    plt.ylabel("RATE PER 1000")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()



    #----------------------------------------------------------
    # Predictive Classification of Factors With Target of Fatal
    #----------------------------------------------------------

    # Logistic regression provides an easily interpretable baseline classifier 
    target = df["FATAL"]
    # Remove target from df 
    feature_matrix = df.drop(columns=["FATAL"])

    # Split data into training and testing values
    # 20% is reserved for testing 
    # Stratify keeps fatal/nonfatal proportions consistent 
    X_train, X_test, y_train, y_test = train_test_split(
        feature_matrix,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target
    )

    # Initialize the logistic regression classifier
    fatality_classifier = LogisticRegression(max_iter=5000)
    # Train the model with training data
    fatality_classifier.fit(X_train, y_train)

    # Predict the probability for Fatal crashes for each crash
    probability_fatal = fatality_classifier.predict_proba(X_test)[:, 1]

    # Evaluate model performance 
    roc_auc = roc_auc_score(y_test, probability_fatal)
    print("ROC AUC: ", roc_auc)

    # Create a Series from the classifier coefficients
    # Positive coefficients increase likelihood 
    coefficients = pd.Series(
        fatality_classifier.coef_[0],
        index=feature_matrix.columns
    ).sort_values()

    # Drop factors that contain keyword other to avoid catchall categories 
    top_coef = coefficients.drop(labels=coefficients.index[coefficients.index.str.contains("OTHER")])
    top_coef = top_coef.tail(5)

    plt.figure(figsize=(10,5))
    top_coef.plot(kind="barh")
    plt.title("Top Positive Regression Coefficients")
    plt.xlabel("Coefficient Value")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_analysis()
