"""Published summaries of the post-hoc explorations E1-E9. Nothing here is recomputed."""

from shared import *
from sources import require

ROOT = "outputs/followup/"
SPECS = {
    "e1": ("E1/totals.csv", ("kind", "metric", "count", "decreased", "tied", "increased",
                             "increased_rate"),
           {"kind": TEXT, "metric": TEXT, "count": INT, "increase": (INT, "increased"),
            "tie": (INT, "tied"), "decrease": (INT, "decreased")}),
    "e2": ("E2/summary.csv", ("sample_size", "representation", "percent", "identity_pairs",
                              "identity_max_abs_difference", "bases", "expected_drop",
                              "simulated_drop", "rms_z", "max_abs_z"),
           {"n": (INT, "sample_size"), "representation": TEXT, "percent": INT,
            "identityGap": (NUM, "identity_max_abs_difference"),
            "expectedDrop": (NUM, "expected_drop"), "simulatedDrop": (NUM, "simulated_drop"),
            "maxAbsZ": (NUM, "max_abs_z")}),
    "e3": ("E3/formula_summary.csv", ("formula", "cells", "mean_abs_error", "max_abs_error"),
           {"formula": TEXT, "cells": INT, "meanErrorPp": (NUM, "mean_abs_error"),
            "maxErrorPp": (NUM, "max_abs_error")}),
    "e4": ("E4/agreement.csv", (
        "kind", "representation", "count", "increased_pairwise", "increased_qinf",
        "increased_both", "agreement", "agreement_low", "agreement_high", "chance", "kappa",
        "kappa_reason", "spearman_rho", "spearman_reason"),
           {"kind": TEXT, "representation": TEXT, "count": INT, "agreement": NUM,
            "agreementLow": (NUM, "agreement_low"), "agreementHigh": (NUM, "agreement_high"),
            "kappa": OPT, "rho": (OPT, "spearman_rho")}),
    "e5": ("E5/concentration_totals.csv", ("reference", "arrangement", "metric", "count",
                                           "decreased", "tied", "increased", "increased_rate"),
           {"reference": TEXT, "arrangement": TEXT, "metric": TEXT, "count": INT,
            "increase": (INT, "increased"), "tie": (INT, "tied"),
            "decrease": (INT, "decreased")}),
    "e5Selection": ("E5/selection_summary.csv", ("method", "representation", "count", "mean",
                                                 "std", "min", "max"),
                    {"method": TEXT, "representation": TEXT, "count": INT, "mean": NUM,
                     "min": INT, "max": INT}),
    "e6": ("E6/summary.csv", ("representation", "predictor", "count", "median_abs_error",
                              "p90_abs_error", "historical_median", "historical_p90",
                              "matches_historical"),
           {"representation": TEXT, "predictor": TEXT, "count": INT,
            "medianPp": (NUM, "median_abs_error"), "p90Pp": (NUM, "p90_abs_error")}),
    "e7": ("E7/prediction_intervals.csv", ("kind", "draws", "pairs", "observed", "mean", "low",
                                           "high", "historical_low", "historical_high",
                                           "matches_historical"),
           {"kind": TEXT, "draws": INT, "pairs": INT, "observed": INT, "mean": NUM, "low": NUM,
            "high": NUM}),
    "e8": ("E8/domains.csv", ("yl1", "subdomains", "eligible", "qualifying_subdomains",
                              "eligible_in_qualifying", "enough_subdomains"),
           {"domain": (INT, "yl1"), "subdomains": INT, "eligible": INT,
            "qualifying": (INT, "qualifying_subdomains")}),
    "e9": ("E9/flow_comparison.csv", (
        "representation", "dimension", "count", "same_direction", "agreement",
        "increased_frozen", "increased_fp32", "only_frozen_increased", "only_fp32_increased",
        "increased_rate_frozen", "increased_rate_fp32", "increased_rate_change",
        "mean_delta_change"),
           {"representation": TEXT, "dimension": INT, "count": INT,
            "increaseFrozen": (INT, "increased_frozen"), "increaseFp32": (INT, "increased_fp32"),
            "same": (INT, "same_direction")}),
}


def build(sources):
    result = {"schema": "explore@1"}
    for name, (path, columns, spec) in SPECS.items():
        result[name] = table(sources.csv(ROOT + path, columns), spec, path)
    eligible = sum(row[2] for row in result["e8"]["rows"])
    exclusions = sources.csv(ROOT + "E8/exclusions.csv", ("step", "matching", "removed",
                                                          "remaining"))
    require(eligible == int(exclusions[-1]["remaining"]), "E8 eligible texts do not add up")
    return {"explore.json": result}, eligible
