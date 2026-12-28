"""The mark of the application, for its window, its icon file and its reports. The same in every theme."""

TILE, RING, STAR = "#12233C", "#5CC8EC", "#F4F8FF"


def mark_svg(size: int) -> str:
    """A star held in the ring of a reticle. Small sizes drop the ticks and get heavier strokes."""
    star = "M12 5.2 Q12.9 11.1 18.8 12 Q12.9 12.9 12 18.8 Q11.1 12.9 5.2 12 Q11.1 11.1 12 5.2Z"
    if size < 32:
        ring = '<circle cx="12" cy="12" r="8.6" stroke-width="1.9"/>'
        star = "M12 5 Q13.3 10.7 19 12 Q13.3 13.3 12 19 Q10.7 13.3 5 12 Q10.7 10.7 12 5Z"
    else:
        ring = '<circle cx="12" cy="12" r="7.7" stroke-width="1.1"/><path stroke-width="1.1" '
        ring += 'd="M12 2.4v3.2M12 18.4v3.2M2.4 12h3.2M18.4 12h3.2"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="{size}" height="{size}" fill="none">'
        f'<rect width="24" height="24" rx="5.2" fill="{TILE}"/>'
        f'<g stroke="{RING}" stroke-linecap="round">{ring}</g><path d="{star}" fill="{STAR}"/></svg>'
    )
