def contact_rows(records, frame_slots, num_slots):
    """Map manual contact annotations to slots with a labeled actor and destination."""
    for frame, contacts in enumerate(records):
        lookup = frame_slots[frame]
        for actor, target in contacts:
            if actor not in lookup or (target > 0 and target not in lookup):
                continue
            destination = lookup[target] if target > 0 else num_slots - target
            yield frame, lookup[actor], destination
