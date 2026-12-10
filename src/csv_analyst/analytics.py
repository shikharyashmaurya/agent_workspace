import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class DataAnalytics:
    """Performs statistical, correlation, dimensionality reduction, and anomaly analytics on a DataFrame."""

    @staticmethod
    def get_numeric_columns(df: pd.DataFrame) -> List[str]:
        """Returns list of numeric column names in the DataFrame."""
        return list(df.select_dtypes(include=[np.number]).columns)

    @classmethod
    def descriptive_statistics(cls, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates IQR and outlier counts for numeric columns. Maintained for backwards compatibility."""
        numeric_cols = cls.get_numeric_columns(df)
        stats_summary = {}

        for col in numeric_cols:
            series = df[col].dropna()
            if series.empty:
                continue

            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            # Count outliers
            outliers = series[(series < lower_bound) | (series > upper_bound)]
            outlier_count = len(outliers)

            stats_summary[col] = {
                "count": len(series),
                "iqr": iqr,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "outlier_count": outlier_count,
                "outlier_percentage": float((outlier_count / len(series)) * 100) if len(series) > 0 else 0.0
            }

        return stats_summary

    @classmethod
    def clean_data(cls, df: pd.DataFrame, impute_strategy: str = "median", cols_to_drop: Optional[List[str]] = None) -> Tuple[str, pd.DataFrame]:
        """Automatically cleans the DataFrame:
        - Drops completely duplicate rows.
        - Drops specified columns (or automatically drops columns with > 80% missing values if None).
        - Attempts to parse numeric columns stored as strings (where conversion has < 20% coercion loss).
        - Attempts to parse datetime columns stored as strings (where conversion has < 20% coercion loss).
        - Imputes remaining null values: selected strategy (median/mean/zero) for numeric, mode or 'Unknown' for categorical.
        - Returns a markdown cleaning log and the cleaned DataFrame.
        """
        df_clean = df.copy()
        log = []

        # 1. Duplicate rows
        initial_rows = len(df_clean)
        df_clean.drop_duplicates(inplace=True)
        dropped_dups = initial_rows - len(df_clean)
        if dropped_dups > 0:
            log.append(f"- Dropped {dropped_dups:,} duplicate rows.")

        # 2. Drop columns
        if cols_to_drop is None:
            # Automatic fallback: drop columns with > 80% nulls
            cols_to_drop = []
            for col in df_clean.columns:
                null_pct = df_clean[col].isnull().sum() / len(df_clean) if len(df_clean) > 0 else 0.0
                if null_pct > 0.8:
                    cols_to_drop.append(col)
                    
        # Filter columns to only those present in df_clean
        cols_to_drop = [c for c in cols_to_drop if c in df_clean.columns]
        if cols_to_drop:
            df_clean.drop(columns=cols_to_drop, inplace=True)
            log.append(f"- Dropped columns: {', '.join(f'`{c}`' for c in cols_to_drop)}")

        # 3. Dynamic Type Conversion
        converted_numeric = []
        converted_datetime = []
        for col in df_clean.columns:
            if df_clean[col].dtype == object or isinstance(df_clean[col].dtype, pd.CategoricalDtype):
                # Try numeric conversion
                non_null_s = df_clean[col].dropna()
                if non_null_s.empty:
                    continue
                try:
                    coerced = pd.to_numeric(non_null_s, errors='coerce')
                    coerced_null_pct = coerced.isnull().sum() / len(non_null_s)
                    if coerced_null_pct < 0.2:
                        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                        converted_numeric.append(col)
                        continue
                except Exception:
                    pass

                # Try datetime conversion
                if df_clean[col].nunique() < 5 or non_null_s.str.len().max() < 6:
                    continue
                try:
                    coerced_dt = pd.to_datetime(non_null_s, errors='coerce')
                    coerced_dt_null_pct = coerced_dt.isnull().sum() / len(non_null_s)
                    if coerced_dt_null_pct < 0.2:
                        df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
                        converted_datetime.append(col)
                except Exception:
                    pass

        if converted_numeric:
            log.append(f"- Converted columns to numeric: {', '.join(f'`{c}`' for c in converted_numeric)}")
        if converted_datetime:
            log.append(f"- Converted columns to datetime: {', '.join(f'`{c}`' for c in converted_datetime)}")

        # 4. Imputation of null values
        imputed_numeric = []
        imputed_categorical = []
        for col in df_clean.columns:
            null_count = df_clean[col].isnull().sum()
            if null_count == 0:
                continue
            if col in cls.get_numeric_columns(df_clean):
                if impute_strategy == "mean":
                    fill_val = df_clean[col].mean()
                    desc = "mean"
                elif impute_strategy == "zero":
                    fill_val = 0.0
                    desc = "0.0"
                else: # default to median
                    fill_val = df_clean[col].median()
                    desc = "median"
                    
                if not pd.isna(fill_val):
                    df_clean[col] = df_clean[col].fillna(fill_val)
                    imputed_numeric.append(f"`{col}` (filled with {desc}={fill_val:.2f})")
                else:
                    df_clean[col] = df_clean[col].fillna(0.0)
                    imputed_numeric.append(f"`{col}` (filled 0.0)")
            else:
                mode_s = df_clean[col].mode()
                if not mode_s.empty:
                    mode_val = mode_s.iloc[0]
                    df_clean[col] = df_clean[col].fillna(mode_val)
                    imputed_categorical.append(f"`{col}` (mode='{mode_val}')")
                else:
                    df_clean[col] = df_clean[col].fillna("Unknown")
                    imputed_categorical.append(f"`{col}` (filled 'Unknown')")

        if imputed_numeric:
            log.append(f"- Imputed missing numeric values in: {', '.join(imputed_numeric)}")
        if imputed_categorical:
            log.append(f"- Imputed missing categorical values in: {', '.join(imputed_categorical)}")

        if not log:
            report_str = "## Data Cleaning Log\nNo cleaning operations were required. The dataset is already clean and complete."
        else:
            report_str = "## Data Cleaning Log\n" + "\n".join(log)

        return report_str, df_clean

    @classmethod
    def outlier_analysis(cls, df: pd.DataFrame) -> Tuple[str, Dict[str, Any]]:
        """Performs Z-score and IQR-based outlier analysis on numeric columns."""
        numeric_cols = cls.get_numeric_columns(df)
        if not numeric_cols:
            return "### Outlier Analysis\n*No numeric columns available in dataset to analyze.*", {}

        report = ["## Outlier Analysis Summary"]
        report.append("Outliers detected using Interquartile Range (IQR, factor=1.5) and Z-score (threshold=3.0) methods.")
        report.append("")
        report.append("| Column | Non-Null Count | IQR Outliers | IQR Outlier % | Z-Score Outliers | Z-Score Outlier % |")
        report.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

        outliers_meta = {}
        for col in numeric_cols:
            series = df[col].dropna()
            if series.empty:
                continue

            # IQR
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            iqr_outliers = series[(series < lower_bound) | (series > upper_bound)]
            iqr_count = len(iqr_outliers)
            iqr_pct = float((iqr_count / len(series)) * 100) if len(series) > 0 else 0.0

            # Z-score
            mean_val = series.mean()
            std_val = series.std()
            if std_val > 0:
                z_scores = (series - mean_val) / std_val
                z_outliers = series[np.abs(z_scores) > 3.0]
                z_count = len(z_outliers)
            else:
                z_count = 0
            z_pct = float((z_count / len(series)) * 100) if len(series) > 0 else 0.0

            report.append(
                f"| `{col}` | {len(series):,} | {iqr_count:,} | {iqr_pct:.2f}% | {z_count:,} | {z_pct:.2f}% |"
            )

            outliers_meta[col] = {
                "count": len(series),
                "iqr": iqr,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "outlier_count": iqr_count,  # Keep IQR outlier count for compatibility
                "outlier_percentage": iqr_pct,
                "z_outlier_count": z_count,
                "z_outlier_percentage": z_pct
            }

        return "\n".join(report), outliers_meta

    @classmethod
    def principal_component_analysis(cls, df: pd.DataFrame, n_components: int = 3) -> Dict[str, Any]:
        """Performs PCA on numerical columns after standardization."""
        numeric_cols = cls.get_numeric_columns(df)
        if len(numeric_cols) < 2:
            raise ValueError("At least 2 numeric columns are required to run PCA.")

        # Keep rows without all NaNs
        df_numeric = df[numeric_cols].dropna(how="all")
        if len(df_numeric) < 2:
            raise ValueError("Not enough rows of data to perform PCA.")

        # Handle NaNs: fill with column mean
        for col in df_numeric.columns:
            if df_numeric[col].isnull().any():
                mean_val = df_numeric[col].mean()
                if not pd.isna(mean_val):
                    df_numeric[col] = df_numeric[col].fillna(mean_val)
                else:
                    df_numeric[col] = df_numeric[col].fillna(0.0)

        # Scale data
        try:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(df_numeric)
        except Exception as e:
            raise ValueError(f"Failed standardizing data: {str(e)}")

        # Perform PCA
        n_comps = min(n_components, len(numeric_cols), len(df_numeric))
        try:
            pca = PCA(n_components=n_comps)
            pca.fit(scaled_data)
        except Exception as e:
            raise ValueError(f"Failed running PCA fit: {str(e)}")

        explained_variance = pca.explained_variance_ratio_.tolist()
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_).tolist()
        
        # Loadings (components x features)
        loadings = {}
        for idx in range(n_comps):
            comp_name = f"PC{idx + 1}"
            comp_loadings = {}
            for col_idx, col_name in enumerate(numeric_cols):
                comp_loadings[col_name] = float(pca.components_[idx, col_idx])
            loadings[comp_name] = comp_loadings

        return {
            "num_components": n_comps,
            "explained_variance_ratio": explained_variance,
            "cumulative_explained_variance": cumulative_variance,
            "loadings": loadings,
            "numeric_columns": numeric_cols
        }

    @classmethod
    def anomaly_detection_and_clustering(cls, df: pd.DataFrame, n_clusters: int = 3) -> Dict[str, Any]:
        """Runs KMeans clustering and Isolation Forest anomaly detection on numeric columns."""
        numeric_cols = cls.get_numeric_columns(df)
        if len(numeric_cols) < 1:
            raise ValueError("At least 1 numeric column is required for clustering & anomaly detection.")

        df_numeric = df[numeric_cols].copy()
        
        # Handle NaNs: fill with column median
        for col in df_numeric.columns:
            if df_numeric[col].isnull().any():
                median_val = df_numeric[col].median()
                if not pd.isna(median_val):
                    df_numeric[col] = df_numeric[col].fillna(median_val)
                else:
                    df_numeric[col] = df_numeric[col].fillna(0.0)

        # Scale data
        try:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(df_numeric)
        except Exception as e:
            raise ValueError(f"Failed standardizing data: {str(e)}")

        # KMeans
        clusters = []
        if len(df_numeric) >= n_clusters:
            try:
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
                cluster_labels = kmeans.fit_predict(scaled_data)
                clusters = [int(label) for label in cluster_labels]
            except Exception as e:
                clusters = [0] * len(df_numeric)
        else:
            clusters = [0] * len(df_numeric)

        # Isolation Forest Anomaly Detection
        anomalies = []
        anomaly_scores = []
        try:
            iso = IsolationForest(contamination=0.05, random_state=42)
            preds = iso.fit_predict(scaled_data)
            scores = iso.decision_function(scaled_data)
            
            anomalies = [int(p) for p in preds]
            anomaly_scores = [float(s) for s in scores]
        except Exception as e:
            anomalies = [1] * len(df_numeric)
            anomaly_scores = [0.0] * len(df_numeric)

        # Identify anomalous row indices
        outlier_indices = [idx for idx, val in enumerate(anomalies) if val == -1]

        # Summarize clusters size
        cluster_counts = {}
        for c in clusters:
            cluster_counts[c] = cluster_counts.get(c, 0) + 1

        return {
            "cluster_counts": cluster_counts,
            "anomaly_count": len(outlier_indices),
            "anomaly_percentage": float((len(outlier_indices) / len(df_numeric)) * 100) if len(df_numeric) > 0 else 0.0,
            "outlier_row_indices": outlier_indices[:50],  # cap to first 50
            "total_outliers": len(outlier_indices),
            "clusters": clusters,
            "anomalies": anomalies,
            "anomaly_scores": anomaly_scores
        }

    @classmethod
    def detect_multicollinearity(cls, df: pd.DataFrame, threshold: float = 0.90) -> List[Tuple[str, str, float]]:
        """Detect pairs of numerical columns with correlation absolute value above threshold."""
        numeric_cols = cls.get_numeric_columns(df)
        if len(numeric_cols) < 2:
            return []
        corr_matrix = df[numeric_cols].corr().abs()
        pairs = []
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                col1 = numeric_cols[i]
                col2 = numeric_cols[j]
                val = corr_matrix.loc[col1, col2]
                if pd.notna(val) and val > threshold:
                    pairs.append((col1, col2, float(val)))
        return sorted(pairs, key=lambda x: x[2], reverse=True)

    @classmethod
    def encode_categorical_features(cls, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, List[str]]:
        """Encodes object and categorical columns to numeric features.
        
        - Low cardinality (<= 10 unique values): One-hot encoding
        - High cardinality (> 10 unique values): Label encoding/mapping
        """
        df_encoded = df.copy()
        encoded_log = []
        
        cols_to_encode = [
            col for col in df_encoded.columns 
            if (df_encoded[col].dtype == object 
                or isinstance(df_encoded[col].dtype, pd.CategoricalDtype)
                or pd.api.types.is_string_dtype(df_encoded[col]))
            and col != target_col
            and not pd.api.types.is_numeric_dtype(df_encoded[col])
        ]
        
        for col in cols_to_encode:
            uniq_count = df_encoded[col].nunique()
            if uniq_count <= 1:
                continue
            elif uniq_count <= 10:
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True, dtype=float)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                df_encoded.drop(columns=[col], inplace=True)
                encoded_log.append(f"One-hot encoded `{col}` (cardinality={uniq_count}) into {list(dummies.columns)}")
            else:
                df_encoded[col], _ = pd.factorize(df_encoded[col])
                df_encoded[col] = df_encoded[col].astype(float)
                encoded_log.append(f"Label encoded `{col}` (cardinality={uniq_count}) to integer mapping")
                
        return df_encoded, encoded_log

    @classmethod
    def remediate_outliers(cls, df: pd.DataFrame, strategy: str = "keep", cols_to_remediate: Optional[List[str]] = None) -> Tuple[pd.DataFrame, List[str]]:
        """Applies outlier remediation (capping or nullifying) to numeric columns."""
        df_clean = df.copy()
        log = []
        if strategy == "keep":
            return df_clean, log
            
        numeric_cols = cls.get_numeric_columns(df_clean)
        if cols_to_remediate:
            numeric_cols = [c for c in numeric_cols if c in cols_to_remediate]
            
        for col in numeric_cols:
            series = df_clean[col].dropna()
            if series.empty:
                continue
            
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers_mask = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
            outlier_count = outliers_mask.sum()
            
            if outlier_count > 0:
                if strategy == "cap":
                    df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
                    log.append(f"Capped {outlier_count} outliers in `{col}` at bounds [{lower_bound:.2f}, {upper_bound:.2f}]")
                elif strategy == "nullify":
                    df_clean.loc[outliers_mask, col] = np.nan
                    log.append(f"Nullified {outlier_count} outliers in `{col}` (set to NaN)")
                    
        return df_clean, log

    @classmethod
    def fit_predictive_baseline(cls, df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
        """Fits a baseline machine learning model and returns performance metrics + feature importances."""
        from sklearn.linear_model import Ridge, LogisticRegression
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.model_selection import cross_val_score
        
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
            
        df_model = df.dropna(subset=[target_col])
        if len(df_model) < 10:
            raise ValueError("Not enough rows (minimum 10) to train a baseline model.")
            
        y = df_model[target_col]
        X = df_model.drop(columns=[target_col])
        
        numeric_features = cls.get_numeric_columns(X)
        if not numeric_features:
            raise ValueError("No numeric features available to fit baseline model.")
            
        X = X[numeric_features].copy()
        
        for col in X.columns:
            if X[col].isnull().any():
                X[col] = X[col].fillna(X[col].median())
                
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        is_classification = False
        unique_y = y.nunique()
        
        if y.dtype == object or isinstance(y.dtype, pd.CategoricalDtype) or (unique_y <= 10 and (y.astype(float).round() == y).all() if y.dropna().dtype in [np.int64, np.float64] else True):
            is_classification = True
            
        if is_classification:
            model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
            cv_scores = cross_val_score(model, X_scaled, y, cv=min(5, unique_y, len(df_model)), scoring='accuracy')
            model.fit(X_scaled, y)
            importances = model.feature_importances_.tolist()
            metric_name = "Accuracy"
            score = float(np.mean(cv_scores))
        else:
            model = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
            cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')
            model.fit(X_scaled, y)
            importances = model.feature_importances_.tolist()
            metric_name = "R² Score"
            score = float(np.mean(cv_scores))
            
        feature_importances = sorted(
            zip(numeric_features, importances),
            key=lambda x: x[1],
            reverse=True
        )
        
        return {
            "is_classification": is_classification,
            "metric_name": metric_name,
            "cv_score": score,
            "importances": feature_importances,
            "target": target_col
        }

    @staticmethod
    def plot_outliers(df: pd.DataFrame, outlier_cols: List[str], output_path: str) -> None:
        """Generates boxplots for outlier columns and saves them to a file."""
        if not outlier_cols:
            return
        cols_to_plot = outlier_cols[:5]
        plt.figure(figsize=(10, 6))
        df[cols_to_plot].boxplot()
        plt.title("Outliers Boxplot (Top Numerical Features)", fontsize=14, fontweight="bold")
        plt.ylabel("Value Range")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    @staticmethod
    def plot_pca_scree(pca_data: Dict[str, Any], output_path: str) -> None:
        """Generates Scree Plot showing Explained Variance and Cumulative Variance and saves to a file."""
        n_comps = pca_data["num_components"]
        exp_var = pca_data["explained_variance_ratio"]
        cum_var = pca_data["cumulative_explained_variance"]
        
        fig, ax1 = plt.subplots(figsize=(10, 5))
        
        ax1.bar(range(1, n_comps + 1), exp_var, alpha=0.7, color="#3b82f6", label="Individual Explained Variance")
        ax1.set_xlabel("Principal Component", fontweight="bold")
        ax1.set_ylabel("Explained Variance Ratio", color="#3b82f6", fontweight="bold")
        ax1.tick_params(axis="y", labelcolor="#3b82f6")
        ax1.set_xticks(range(1, n_comps + 1))
        ax1.set_xticklabels([f"PC{i}" for i in range(1, n_comps + 1)])
        
        ax2 = ax1.twinx()
        ax2.plot(range(1, n_comps + 1), cum_var, color="#a855f7", marker="o", linewidth=2, label="Cumulative Explained Variance")
        ax2.set_ylabel("Cumulative Explained Variance", color="#a855f7", fontweight="bold")
        ax2.tick_params(axis="y", labelcolor="#a855f7")
        
        plt.title("PCA Scree Plot (Explained Variance)", fontsize=14, fontweight="bold")
        fig.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    @staticmethod
    def plot_anomaly_clusters(df: pd.DataFrame, anomaly_data: Dict[str, Any], output_path: str) -> None:
        """Generates scatter plot of KMeans clusters projected on PCA dimensions, with anomalies highlighted."""
        numeric_cols = DataAnalytics.get_numeric_columns(df)
        if len(numeric_cols) < 2:
            return
            
        df_numeric = df[numeric_cols].copy()
        for col in df_numeric.columns:
            if df_numeric[col].isnull().any():
                df_numeric[col] = df_numeric[col].fillna(df_numeric[col].median())
                
        try:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(df_numeric)
            pca = PCA(n_components=2)
            projected = pca.fit_transform(scaled_data)
        except Exception:
            return
            
        clusters = anomaly_data.get("clusters", [0] * len(df))
        anomalies = anomaly_data.get("anomalies", [1] * len(df))
        
        plt.figure(figsize=(10, 6))
        plt.scatter(projected[:, 0], projected[:, 1], c=clusters, cmap="viridis", alpha=0.6, label="Clusters")
        
        anomaly_indices = [idx for idx, val in enumerate(anomalies) if val == -1]
        if anomaly_indices:
            plt.scatter(
                projected[anomaly_indices, 0], 
                projected[anomaly_indices, 1], 
                facecolors="none", 
                edgecolors="#ef4444", 
                s=100, 
                linewidths=1.5, 
                label="Detected Anomalies"
            )
            
        plt.title("Clustering & Anomaly Detection Projection", fontsize=14, fontweight="bold")
        plt.xlabel("Principal Component 1 (PC1)", fontweight="bold")
        plt.ylabel("Principal Component 2 (PC2)", fontweight="bold")
        plt.legend(loc="best")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    @staticmethod
    def plot_feature_importances(importances: List[Tuple[str, float]], output_path: str) -> None:
        """Generates a bar chart of feature importances and saves to a file."""
        if not importances:
            return
        top_importances = importances[:10]
        features, scores = zip(*top_importances)
        
        plt.figure(figsize=(10, 5))
        plt.barh(features[::-1], scores[::-1], color="#22c55e", alpha=0.8)
        plt.title("Feature Importance Baseline Model", fontsize=14, fontweight="bold")
        plt.xlabel("Importance Score")
        plt.grid(True, axis="x", linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

    @staticmethod
    def plot_time_series_trend(df: pd.DataFrame, datetime_col: str, numeric_col: str, output_path: str) -> None:
        """Generates a trend plot for a time series column and rolling average and saves it."""
        try:
            df_ts = df.dropna(subset=[datetime_col, numeric_col]).copy()
            df_ts[datetime_col] = pd.to_datetime(df_ts[datetime_col])
            df_ts = df_ts.sort_values(by=datetime_col)
            
            plt.figure(figsize=(12, 6))
            plt.plot(df_ts[datetime_col], df_ts[numeric_col], label="Actual Value", color="#3b82f6", alpha=0.4)
            
            window = max(2, len(df_ts) // 10)
            df_ts["rolling_mean"] = df_ts[numeric_col].rolling(window=window, min_periods=1).mean()
            plt.plot(df_ts[datetime_col], df_ts["rolling_mean"], label=f"Rolling Average (Window={window})", color="#ef4444", linewidth=2.5)
            
            plt.title(f"Time Series Trend: `{numeric_col}` over `{datetime_col}`", fontsize=14, fontweight="bold")
            plt.xlabel("Date/Time", fontweight="bold")
            plt.ylabel(numeric_col, fontweight="bold")
            plt.legend(loc="best")
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.tight_layout()
            plt.savefig(output_path, dpi=150)
            plt.close()
        except Exception:
            pass
