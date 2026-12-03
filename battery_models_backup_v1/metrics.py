def calculate_rated_soh(measured_capacity_ah, rated_capacity_ah):
    if rated_capacity_ah <= 0:
        raise ValueError("Rated capacity must be greater than 0")

    soh = (measured_capacity_ah / rated_capacity_ah) * 100
    return max(0.0, min(100.0, soh))


def calculate_reference_soh(measured_capacity_ah, reference_capacity_ah):
    if reference_capacity_ah <= 0:
        raise ValueError("Reference capacity must be greater than 0")

    soh = (measured_capacity_ah / reference_capacity_ah) * 100
    return max(0.0, min(100.0, soh))