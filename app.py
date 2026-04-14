import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import matplotlib.pyplot as plt

st.title("Outlier Detection System (Dual Mode)")

file = st.file_uploader("Upload CSV or Excel Dataset")

if file:
    if file.name.endswith('.csv'):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    st.write(df.head())

    numeric_data = df.select_dtypes(include=['number'])

    if numeric_data.shape[1] == 0:
        st.error("No numeric data found!")
    else:

        # 🔥 MODE SELECT
        mode = st.radio("Select Mode", ["Use Existing Data", "Inject Outliers"])

        num_outliers = 0

        if mode == "Inject Outliers":
            num_outliers = st.number_input(
                "Enter number of outliers",
                0, len(df), 0
            )

        if st.button("Run Detection"):

            df['True_Label'] = 1

            # 🔥 Injection mode
            if mode == "Inject Outliers" and num_outliers > 0:
                idx = np.random.choice(df.index, int(num_outliers), replace=False)
                df.loc[idx, numeric_data.columns] *= 10
                df.loc[idx, 'True_Label'] = -1

            # Update data
            numeric_data = df.select_dtypes(include=['number'])

            # Contamination
            contamination = (
                num_outliers / len(df)
                if mode == "Inject Outliers" and num_outliers > 0
                else 0.01
            )

            # Models
            iso = IsolationForest(contamination=contamination, n_estimators=200, random_state=42)
            df['IF'] = iso.fit_predict(numeric_data)

            lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
            df['LOF'] = lof.fit_predict(numeric_data)

            svm = OneClassSVM(nu=0.1)
            df['SVM'] = svm.fit_predict(numeric_data)

            # 🔥 Only evaluate metrics if injected
            if mode == "Inject Outliers" and num_outliers > 0:

                true = (df['True_Label'] == -1).astype(int)
                if_pred = (df['IF'] == -1).astype(int)
                lof_pred = (df['LOF'] == -1).astype(int)
                svm_pred = (df['SVM'] == -1).astype(int)

                iso_acc = accuracy_score(true, if_pred)

                st.subheader("Isolation Forest Accuracy")
                st.success(f"Accuracy: {iso_acc:.4f}")

                results = {
                    "Model": ["Isolation Forest", "LOF", "SVM"],
                    "Precision": [
                        precision_score(true, if_pred, zero_division=0),
                        precision_score(true, lof_pred, zero_division=0),
                        precision_score(true, svm_pred, zero_division=0)
                    ],
                    "Recall": [
                        recall_score(true, if_pred, zero_division=0),
                        recall_score(true, lof_pred, zero_division=0),
                        recall_score(true, svm_pred, zero_division=0)
                    ],
                    "F1 Score": [
                        f1_score(true, if_pred, zero_division=0),
                        f1_score(true, lof_pred, zero_division=0),
                        f1_score(true, svm_pred, zero_division=0)
                    ]
                }

                result_df = pd.DataFrame(results)

                st.subheader("Model Comparison")
                st.write(result_df)

                # Graphs
                plt.figure()
                plt.bar(result_df["Model"], result_df["F1 Score"])
                st.pyplot(plt)

            else:
                st.info("Metrics not shown (no ground truth available)")

            # 🔥 Visualization (always)
            st.subheader("Outlier Visualization")

            col = numeric_data.columns[0]

            normal = df[df['IF'] == 1]
            outliers = df[df['IF'] == -1]

            plt.figure()
            plt.scatter(normal.index, normal[col], label="Normal", alpha=0.6)
            plt.scatter(outliers.index, outliers[col], label="Outliers", marker='x')
            plt.legend()
            st.pyplot(plt)

            st.subheader("Detected Outliers")
            st.write(df[df['IF'] == -1])