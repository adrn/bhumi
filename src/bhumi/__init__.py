"""Bhumi — a web viewer for Gaia data releases (DR3, DR4)."""

SITE_URL = "https://bhumi.flatironinstitute.org"

# Paper acknowledgement, shown in the page footer and written into exported
# files; edit here only.
ACKNOWLEDGEMENT = (
    f"This research has made use of Bhumi ({SITE_URL}), a web-based viewer "
    "for Gaia data developed at the Flatiron Institute."
)

# Gaia mission links used for crediting Gaia on every page. Sources: the DR4
# bulk-download files (_citation.txt, _license.txt, _disclaimer.txt) and
# ESA's Gaia web pages.
GAIA_LINKS = {
    "mission": "https://www.cosmos.esa.int/web/gaia",
    "dpac": "https://www.cosmos.esa.int/web/gaia/dpac/consortium",
    "archive": "https://gea.esac.esa.int/archive/",
    "credits": "https://www.cosmos.esa.int/web/gaia-users/credits",
    "license": "https://www.cosmos.esa.int/web/gaia-users/license",
}
