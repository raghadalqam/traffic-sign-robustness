"""
degradations.py
Simulated poor-visibility conditions. They are applied ONLY to copies of the test images
(32x32 uint8 RGB), never to training data and never to files on disk.

All functions are deterministic (no randomness), so HOG+SVM and the CNN see exactly
the same degraded pixels.
"""
import numpy as np
import cv2

from config import FOG_AIRLIGHT


def gaussian_blur(images, sigma):
    """Blur = each pixel becomes a weighted average of its neighbours.
    Weights follow a 2-D Gaussian bell curve with standard deviation `sigma` (pixels).
    Larger sigma -> wider bell -> stronger blur (similar to defocus / motion smear)."""
    # kernel size (0, 0) tells OpenCV to compute a suitable size from sigma
    return np.array([cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
                     for img in images])


def reduce_brightness(images, factor):
    """Darkness: multiply every pixel value by `factor` (< 1), e.g. 0.35 keeps 35% of the light.
    The result is rounded back to whole numbers 0..255, like a camera image,
    so very dark images also lose fine intensity steps."""
    darker = images.astype(np.float32) * factor
    return np.clip(np.round(darker), 0, 255).astype(np.uint8)


def add_fog(images, transmission, airlight=FOG_AIRLIGHT):
    """Fog with the standard atmospheric scattering model (Koschmieder):
           I_fog = I * t + A * (1 - t)
    t = transmission (how much of the sign's own light reaches the camera, 0..1)
    A = airlight (the bright grey colour of the fog itself).
    Small t -> the sign fades into a uniform grey veil and contrast is reduced.
    We use one t for the whole image (homogeneous fog), because a sign is small
    and is roughly at one distance from the camera."""
    foggy = images.astype(np.float32) * transmission + airlight * (1.0 - transmission)
    return np.clip(np.round(foggy), 0, 255).astype(np.uint8)


def apply_condition(images, condition, parameter):
    """One entry point used by the evaluation script."""
    if condition == "clean":
        return images.copy()
    if condition == "blur":
        return gaussian_blur(images, parameter)
    if condition == "dark":
        return reduce_brightness(images, parameter)
    if condition == "fog":
        return add_fog(images, parameter)
    raise ValueError(f"Unknown condition: {condition}")
