"""Isolated exposure-sidecar loader for NEW diagnostic objects only.

Official metadata and old models remain unchanged. This restores a recorded
matrix; it does not estimate or fit exposure from any image.
"""
def restore_keyframe_colour(keyframe, row, torch):
    if keyframe.info["name"] != row["name"]:
        raise ValueError("Exposure sidecar keyframe identity mismatch")
    value = torch.as_tensor(row["colour_corr"], dtype=keyframe.colour_corr.dtype,
                            device=keyframe.colour_corr.device)
    if tuple(value.shape) != (3, 4) or not torch.isfinite(value).all().item():
        raise ValueError("Invalid recorded colour matrix")
    with torch.no_grad():
        keyframe.colour_corr.copy_(value)

