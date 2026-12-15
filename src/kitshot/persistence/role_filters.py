"""Role predicates shared by roster, gallery and dashboard reads."""

from kitshot.core.records import CLUB_MEDIA_ROLES, CLUB_SUPPORT_ROLES

# Interpolate only the fixed role vocabulary. Query inputs remain bound parameters.
CLUB_MEDIA_ROLES_SQL = ", ".join(f"'{role}'" for role in CLUB_MEDIA_ROLES)
CLUB_SUPPORT_ROLES_SQL = ", ".join(f"'{role}'" for role in CLUB_SUPPORT_ROLES)


STAFF_ROLE_FILTER = f"(p.is_staff = 1 OR p.media_role IN ({CLUB_SUPPORT_ROLES_SQL}))"
MEDIA_ROLE_FILTER = f"(p.media_role IS NOT NULL AND p.media_role NOT IN ({CLUB_SUPPORT_ROLES_SQL}))"
