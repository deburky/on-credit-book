"""
MLP Scorecard Analysis: Extract interpretable scorecards from trained neural network weights.

This script analyzes the weight matrices from a trained MLP to:
1. Build scorecards per feature by unifying weights with log-odds scaling
2. Evaluate layer importance and contribution to predictions
3. Provide interpretable feature attributions similar to traditional credit scoring
"""

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set plotting style
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Latin Modern Math"],
        "axes.labelsize": 14,
        "font.size": 14,
    }
)


class MLPScorecardAnalyzer:
    """Analyze MLP weights and build interpretable scorecards."""

    def __init__(
        self, weights: Dict[str, np.ndarray], feature_names: Optional[list] = None
    ):
        """
        Initialize the analyzer with trained weights.

        Args:
            weights: Dictionary containing 'W1', 'b1', 'W2', 'b2'
            feature_names: List of feature names for interpretation
        """
        self.W1 = weights["W1"]  # Shape: (hidden_size, input_size)
        self.b1 = weights["b1"]  # Shape: (hidden_size,)
        self.W2 = weights["W2"]  # Shape: (hidden_size,)
        self.b2 = weights["b2"]  # Scalar

        self.hidden_size, self.input_size = self.W1.shape
        self.feature_names = feature_names or [
            f"Feature_{i}" for i in range(self.input_size)
        ]

    def compute_log_odds_scaling(self) -> np.ndarray:
        """
        Compute log-odds scaling factors for each hidden unit.

        The scaling factor represents how much each hidden unit contributes
        to the final log-odds (logit) of the output.

        Returns:
            Array of shape (hidden_size,) with scaling factors
        """
        # W2 represents the contribution of each hidden unit to the final logit
        # (before the sigmoid activation)
        return self.W2

    def build_feature_scorecards(self) -> pd.DataFrame:
        # sourcery skip: class-extract-method
        """
        Build scorecards for each feature by combining W1 and W2 weights.

        For each feature, we compute its total contribution to the log-odds
        by summing across all hidden units, weighted by their importance (W2).

        Returns:
            DataFrame with feature scorecards
        """
        log_odds_scaling = self.compute_log_odds_scaling()

        # Compute effective weight for each feature
        # Shape: (input_size,) = sum over hidden units of (W1 * W2)
        feature_scores = np.dot(log_odds_scaling, self.W1)

        # Build scorecard dataframe
        scorecard_df = pd.DataFrame(
            {
                "Feature": self.feature_names,
                "Score_Weight": feature_scores,
                "Abs_Weight": np.abs(feature_scores),
                "Direction": [
                    "Positive" if w > 0 else "Negative" for w in feature_scores
                ],
            }
        )

        scorecard_df = scorecard_df.sort_values("Abs_Weight", ascending=False)
        scorecard_df["Rank"] = range(1, len(scorecard_df) + 1)

        return scorecard_df

    def evaluate_hidden_unit_importance(self) -> pd.DataFrame:
        """
        Evaluate the importance of each hidden unit.

        Importance is measured by:
        1. Output weight magnitude (|W2|)
        2. Input weight magnitude (||W1||)
        3. Combined importance score

        Returns:
            DataFrame with hidden unit importance metrics
        """
        # Output importance: how much each hidden unit affects the final prediction
        output_importance = np.abs(self.W2)

        # Input importance: how much each hidden unit is affected by inputs
        input_importance = np.linalg.norm(self.W1, axis=1)

        # Combined importance: product of input and output importance
        combined_importance = output_importance * input_importance

        importance_df = pd.DataFrame(
            {
                "Hidden_Unit": [f"H{i}" for i in range(self.hidden_size)],
                "Output_Weight": self.W2,
                "Output_Importance": output_importance,
                "Input_Importance": input_importance,
                "Combined_Importance": combined_importance,
                "Bias": self.b1,
            }
        )

        importance_df = importance_df.sort_values(
            "Combined_Importance", ascending=False
        )
        importance_df["Rank"] = range(1, len(importance_df) + 1)

        return importance_df

    def compute_feature_attribution_per_unit(self) -> pd.DataFrame:
        """
        Compute feature attribution for each hidden unit.

        Shows how each feature contributes to each hidden unit's activation.

        Returns:
            DataFrame with feature attributions per hidden unit
        """
        records = []
        for h in range(self.hidden_size):
            records.extend(
                {
                    "Hidden_Unit": f"H{h}",
                    "Feature": self.feature_names[f],
                    "Weight": self.W1[h, f],
                    "Abs_Weight": np.abs(self.W1[h, f]),
                    "Output_Scaling": self.W2[h],
                    "Effective_Contribution": self.W1[h, f] * self.W2[h],
                }
                for f in range(self.input_size)
            )
        return pd.DataFrame(records)

    def decompose_prediction(self, X: np.ndarray, activation_fn=np.tanh) -> Dict:
        """
        Decompose a prediction into layer-wise contributions.

        Args:
            X: Input features, shape (n_samples, input_size)
            activation_fn: Activation function used in hidden layer

        Returns:
            Dictionary with decomposition results
        """
        # Layer 1: Input to hidden
        Z1 = np.dot(X, self.W1.T) + self.b1  # (n_samples, hidden_size)
        H = activation_fn(Z1)

        # Layer 2: Hidden to output
        Z2 = np.dot(H, self.W2.T) + self.b2  # (n_samples,)

        # Contribution of each hidden unit to the logit
        hidden_contributions = H * self.W2  # (n_samples, hidden_size)

        # Contribution of each feature through each hidden unit
        # For each sample, feature f contributes X[f] * W1[h,f] to hidden unit h
        # Then hidden unit h contributes H[h] * W2[h] to output
        feature_contributions = np.zeros((X.shape[0], self.input_size))
        for f in range(self.input_size):
            # Sum over all hidden units
            for h in range(self.hidden_size):
                # Approximate contribution (linear approximation)
                feature_contributions[:, f] += X[:, f] * self.W1[h, f] * self.W2[h]

        return {
            "Z1": Z1,
            "H": H,
            "Z2": Z2,
            "hidden_contributions": hidden_contributions,
            "feature_contributions": feature_contributions,
            "bias_contribution": self.b2,
        }


def plot_feature_scorecard(
    scorecard_df: pd.DataFrame,
    save_path: Optional[Path] = None,
    grayscale: bool = False,
):
    """Plot feature scorecard as a horizontal bar chart."""
    fig, ax = plt.subplots(figsize=(10, 6))

    if grayscale:
        colors = [
            "#555555" if d == "Negative" else "#888888"
            for d in scorecard_df["Direction"]
        ]
    else:
        colors = [
            "#d62728" if d == "Negative" else "#2ca02c"
            for d in scorecard_df["Direction"]
        ]

    ax.barh(
        scorecard_df["Feature"], scorecard_df["Score_Weight"], color=colors, alpha=0.7
    )
    ax.axvline(x=0, color="black", linestyle="-", linewidth=0.8)
    ax.set_xlabel("Score Weight (Log-Odds Contribution)")
    ax.set_title("Feature Scorecard: Contribution to Default Probability")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    if save_path:
        pil_kwargs = {"mode": "L"} if grayscale else {}
        plt.savefig(save_path, dpi=600, bbox_inches="tight", pil_kwargs=pil_kwargs)


def plot_weight_heatmap(
    analyzer: MLPScorecardAnalyzer,
    save_path: Optional[Path] = None,
    grayscale: bool = False,
):
    """Plot heatmap of W1 weights with W2 scaling."""
    # Determine common color scale for both W1 and W2
    vmin = min(analyzer.W1.min(), analyzer.W2.min())
    vmax = max(analyzer.W1.max(), analyzer.W2.max())

    cmap = "Greys" if grayscale else "RdBu_r"

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        gridspec_kw={"width_ratios": [4, 1], "wspace": 0.3},
    )

    # W1 heatmap - no colorbar
    sns.heatmap(
        analyzer.W1,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        alpha=0.7,
        center=0,
        vmin=vmin,
        vmax=vmax,
        xticklabels=analyzer.feature_names,
        yticklabels=[f"H{i + 1}" for i in range(analyzer.hidden_size)],
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title(r"$W_1$: Input $\rightarrow$ Hidden")
    axes[0].set_xlabel("Input Features")
    axes[0].set_ylabel("Hidden Units")

    # W2 as vertical bar with shared colorbar
    w2_matrix = analyzer.W2.reshape(-1, 1)
    sns.heatmap(
        w2_matrix,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        alpha=0.7,
        center=0,
        vmin=vmin,
        vmax=vmax,
        yticklabels=[f"H{i + 1}" for i in range(analyzer.hidden_size)],
        xticklabels=["PD"],
        ax=axes[1],
        cbar_kws={"label": "Weight"},
    )
    axes[1].set_title(r"$W_2$: Hidden $\rightarrow$ Output")
    axes[1].set_ylabel("")

    plt.tight_layout()
    if save_path:
        pil_kwargs = {"mode": "L"} if grayscale else {}
        plt.savefig(save_path, dpi=300, bbox_inches="tight", pil_kwargs=pil_kwargs)


if __name__ == "__main__":
    # Example usage with dummy weights
    np.random.seed(42)

    # Simulate trained weights (replace with actual trained weights)
    example_weights = {
        "W1": np.random.randn(3, 2) * 0.5,
        "b1": np.random.randn(3) * 0.1,
        "W2": np.random.randn(3) * 0.5,
        "b2": np.random.randn() * 0.1,
    }

    feature_names = ["High Debt", "Low Income"]

    # Initialize analyzer
    analyzer = MLPScorecardAnalyzer(example_weights, feature_names)

    # Build feature scorecards
    print("=" * 60)
    print("FEATURE SCORECARD")
    print("=" * 60)
    scorecard = analyzer.build_feature_scorecards()
    print(scorecard.to_string(index=False))
    print()

    # Evaluate hidden unit importance
    print("=" * 60)
    print("HIDDEN UNIT IMPORTANCE")
    print("=" * 60)
    importance = analyzer.evaluate_hidden_unit_importance()
    print(importance.to_string(index=False))
    print()

    # Feature attribution per unit
    print("=" * 60)
    print("FEATURE ATTRIBUTION PER HIDDEN UNIT")
    print("=" * 60)
    attribution = analyzer.compute_feature_attribution_per_unit()
    print(attribution.to_string(index=False))
    print()

    # Create visualizations
    ROOT = Path(__file__).resolve().parent.parent
    save_dir = ROOT / "images" / "chapter_3"
    save_dir.mkdir(parents=True, exist_ok=True)

    plot_feature_scorecard(scorecard, save_dir / "mlp_feature_scorecard.png")
    plot_weight_heatmap(analyzer, save_dir / "mlp_weight_heatmap.png")
