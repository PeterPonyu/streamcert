"""Certificates for the detections of a stream of images, from labels chosen by a coin."""
from .certificates import (centred_weights, certify_sample, equal_weights, held_radius, learned_weights, one_radius, true_radius)
from .matching import RADII, THRESHOLDS, MatchingTable, box_distance, matching_radii, pose_distance
from .monitor import Claim, StreamMonitor
from .tuning import Forecast, choose_threshold

__version__ = "1.0.0"
__all__ = ["Claim", "Forecast", "MatchingTable", "RADII", "StreamMonitor", "THRESHOLDS", "box_distance", "centred_weights",
           "certify_sample", "choose_threshold", "equal_weights", "held_radius", "learned_weights", "matching_radii", "one_radius",
           "pose_distance", "true_radius"]
