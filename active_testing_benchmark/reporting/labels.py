"""Presentation labels shared by the tables and the figures of the thesis analysis."""

METHOD_LABELS = {
    "StratifiedSampleMeanProportional": "Stratified (prop.)",
    "StratifiedSampleMeanBalanced": "Stratified (bal.)",
    "KossenActiveTesting": "Kossen",
    "PredictionPoweredActiveTesting": "PPAT",
    "ActiveSurrogateEstimator": "ASE",
}
# Surrogate tiers in column order, labelled by their surrogate.
TIER_LABELS = {"cheap": "Forest", "expensive": "Deep ensemble"}
# Reader-facing names of the surrogate tiers' cost. The tier values `cheap` and `expensive`
# stay as identifiers in result files, configs and output file names.
TIER_COST_LABELS = {"cheap": "low-cost", "expensive": "high-cost"}
# Diseases in column and panel order.
DISEASE_LABELS = {"dr": "DR", "glaucoma": "Glaucoma"}
# Short names of each disease's class indices (see `config.CLASS_TO_IDX`) for image captions.
CLASS_LABELS = {
    "dr": {0: "Non-VT DR", 1: "VT DR"},
    "glaucoma": {0: "No glaucoma", 1: "Glaucoma"},
}
