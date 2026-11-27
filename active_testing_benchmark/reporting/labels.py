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
# Diseases in column and panel order.
DISEASE_LABELS = {"dr": "DR", "glaucoma": "Glaucoma"}
