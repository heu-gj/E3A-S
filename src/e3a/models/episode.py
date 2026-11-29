def forward_window(
    model,
    window,
    device,
    *,
    memory=None,
    previous_cutoff=None,
    forecast_context=None,
    use_memory=None,
):
    """Apply a window and exclude previously scored frames in a paired episode."""
    options = {}
    if memory is not None:
        options["memory"] = memory
    if forecast_context is not None:
        options["forecast_context"] = forecast_context
    if use_memory is not None and getattr(model, "memory_update", None) is not None:
        options["use_memory"] = use_memory
    if "view_indices" in window:
        options["view_indices"] = window["view_indices"]
    outputs, memory = model(window["rgb"].to(device), window["frame_timestamps_sec"], **options)
    if previous_cutoff is not None and "new_observation_frames" not in outputs:
        outputs["new_observation_frames"] = (
            window["frame_timestamps_sec"] > previous_cutoff[:, None]
        ).to(device)
    return outputs, memory
