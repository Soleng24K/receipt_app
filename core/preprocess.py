"""ELA image and field cropping, the same way as in training.

- ela_image(image) -> ELA computed on the FULL image
- crop_field(image, ela, box) -> RGB and ELA crops resized to 128 x 512 without stretching
- to_tensor(rgb_crop, ela_crop) -> 6-channel normalised input
Owner: Thy Sovanrina.
"""
